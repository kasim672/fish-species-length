#!/usr/bin/env bash
# Run every experiment of the protocol in order: tests, E1, E2, E3, E4, E5b, E6, E6b.
#
#   bash scripts/run_all_experiments.sh              full run
#   SMOKE=1 bash scripts/run_all_experiments.sh      8 instances per split, one perturbation family at severity 1,
#                                                    outputs under $SMOKE_DIR (default /tmp/fish_smoke), results/ untouched
#
# Each step is skipped when its outputs are complete, so the script can be restarted after a stop.
# Environment (all optional):
#   PYTHON          interpreter (default: python)
#   GPU_LOCK        lock file shared by GPU jobs (default /tmp/s2_gpu.lock)
#   RUN_MARKER_DIR  folder for the marker files fish_gpu_done and fish_all_done (default outputs/markers)
#   SMOKE_DIR       smoke output folder (default /tmp/fish_smoke)
# Logs: outputs/logs/<step>.log. Features: data/features. Result tables: results/species, results/species_autofish,
# results/length. Crop cache: data/cache/crops. All of these except results/ are git-ignored.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

export HF_HUB_OFFLINE=1
PY="${PYTHON:-python}"
GPU_LOCK="${GPU_LOCK:-/tmp/s2_gpu.lock}"
SMOKE="${SMOKE:-0}"
BACKBONES=(bioclip dinov2_s vit_s16 resnet50)

if [[ "$SMOKE" == "1" ]]; then
  SMOKE_DIR="${SMOKE_DIR:-/tmp/fish_smoke}"
  LOG_DIR="$SMOKE_DIR/logs"
  MARKER_DIR="$SMOKE_DIR/markers"      # smoke runs never write the real markers
  LENGTH_DIR="$SMOKE_DIR/results/length"
  mkdir -p "$LOG_DIR" "$MARKER_DIR" "$LENGTH_DIR"
  "$PY" scripts/make_smoke_root.py deepfish_market --out "$SMOKE_DIR" --n 8
  "$PY" scripts/make_smoke_root.py autofish --out "$SMOKE_DIR" --n 8
  CFG="$SMOKE_DIR/deepfish_market.yaml"
  CFG_AF="$SMOKE_DIR/autofish.yaml"
  DATA_ROOT="$SMOKE_DIR/deepfish_market/data"
  AF_ROOT="$SMOKE_DIR/autofish/data"
  SYN_N=8
  TRAY_ARGS=(--max-pictures 8)
else
  LOG_DIR="outputs/logs"
  MARKER_DIR="${RUN_MARKER_DIR:-outputs/markers}"
  LENGTH_DIR="results/length"
  mkdir -p "$LOG_DIR" "$MARKER_DIR" "$LENGTH_DIR"
  CFG="configs/species.yaml"
  CFG_AF="configs/species_autofish.yaml"
  DATA_ROOT="data"
  AF_ROOT="data"
  SYN_N=50
  TRAY_ARGS=()
fi

gpu() { flock -w 3600 "$GPU_LOCK" choom -n 900 -- "$@"; }
heavy() { choom -n 900 -- "$@"; }
log() { printf '%s %s\n' "$(date '+%F %T')" "$*"; }

# step NAME: skipped when done_NAME succeeds, otherwise do_NAME runs with its output appended to $LOG_DIR/NAME.log.
step() {
  local name=$1
  if "done_$name" >/dev/null 2>&1; then
    log "[$name] outputs complete, skipped"
    return 0
  fi
  log "[$name] start (log: $LOG_DIR/$name.log)"
  set +e   # errexit is ignored inside a tested command, so run the step in a subshell with its own errexit
  ( set -e; "do_$name" ) >>"$LOG_DIR/$name.log" 2>&1
  local rc=$?
  set -e
  if [[ $rc -ne 0 ]]; then
    log "[$name] FAILED (exit $rc), see $LOG_DIR/$name.log"
    exit 1
  fi
  if ! "done_$name" >/dev/null 2>&1; then
    log "[$name] FAILED: the step ended but its outputs are incomplete, see $LOG_DIR/$name.log"
    exit 1
  fi
  log "[$name] finished"
}

status() { "$PY" -m src.train.step_status "$@"; }
cache() { heavy "$PY" -m src.data.crop_cache build "$1" --root "$2" --splits "${@:3}"; }

# ---- tests (stamp keyed to the content of the sources)
sources_hash() { find src tests scripts configs -type f \( -name '*.py' -o -name '*.yaml' -o -name '*.sh' \) -print0 | sort -z | xargs -0 sha1sum | sha1sum | cut -d' ' -f1; }
done_tests() { [[ -f "$LOG_DIR/tests.ok" && "$(cat "$LOG_DIR/tests.ok")" == "$(sources_hash)" ]]; }
do_tests() { gpu "$PY" -m pytest -q -p no:cacheprovider && sources_hash >"$LOG_DIR/tests.ok"; }

# ---- E1 features, 4 backbones x train and test (one process per backbone)
done_e1() { status features --config "$CFG" --splits train test; }
do_e1() {
  cache deepfish_market "$DATA_ROOT" train test
  for b in "${BACKBONES[@]}"; do
    gpu "$PY" -m src.train.extract_features --config "$CFG" --backbone "$b" --split train test
  done
}

# ---- E2 zero-shot BioCLIP
done_e2() { status results --config "$CFG" --kind zeroshot; }
do_e2() { heavy "$PY" -m src.train.zero_shot --config "$CFG"; }

# ---- E3 k-shot classifiers (CPU)
done_e3() { status results --config "$CFG" --kind kshot; }
do_e3() { heavy "$PY" -m src.train.fit_kshot --config "$CFG"; }

# ---- E4 perturbations: every family and severity in one process per backbone, then scoring
done_e4_features() { status features --config "$CFG" --splits test --perturb; }
do_e4_features() {
  cache deepfish_market "$DATA_ROOT" train test
  for b in "${BACKBONES[@]}"; do
    gpu "$PY" -m src.train.extract_features --config "$CFG" --backbone "$b" --split test --perturb-all
  done
}
done_e4() { done_e4_features && status results --config "$CFG" --kind perturbation; }
do_e4() {
  done_e4_features || do_e4_features
  heavy "$PY" -m src.train.fit_kshot --config "$CFG" --perturbation-only
}

# ---- E5b AutoFish within-setting: features for train, val, test, then the k-shot classifiers
done_e5b() { status features --config "$CFG_AF" --splits train val test && status results --config "$CFG_AF" --kind kshot; }
do_e5b() {
  cache autofish "$AF_ROOT" train val test
  for b in "${BACKBONES[@]}"; do
    gpu "$PY" -m src.train.extract_features --config "$CFG_AF" --backbone "$b" --split train val test
  done
  heavy "$PY" -m src.train.fit_kshot --config "$CFG_AF"
}

# ---- E6 synthetic renders with known length, classical and MobileSAM
done_e6() { status json "$LENGTH_DIR/synthetic.json" "$LENGTH_DIR/synthetic_sam.json"; }
do_e6() {
  [[ -f "$LENGTH_DIR/synthetic.json" ]] || heavy "$PY" scripts/evaluate_length.py synthetic --n "$SYN_N" --out "$LENGTH_DIR/synthetic.json"
  [[ -f "$LENGTH_DIR/synthetic_sam.json" ]] || gpu "$PY" scripts/evaluate_length.py synthetic --n "$SYN_N" --segmenter mobile_sam --device cuda --out "$LENGTH_DIR/synthetic_sam.json"
}

# ---- E6b mask length on tray pictures (scale-free consistency, not an error in cm)
done_e6b() { status json "$LENGTH_DIR/tray_test.json"; }
do_e6b() { gpu "$PY" scripts/evaluate_length.py tray --split test --device cuda --root "$DATA_ROOT" ${TRAY_ARGS[@]+"${TRAY_ARGS[@]}"} --out "$LENGTH_DIR/tray_test.json"; }

log "mode: $([[ "$SMOKE" == "1" ]] && echo smoke || echo full); logs in $LOG_DIR; markers in $MARKER_DIR"
step tests
step e1
step e2
step e3
step e4
step e5b
step e6
step e6b
touch "$MARKER_DIR/fish_gpu_done"
log "last GPU step complete, marker $MARKER_DIR/fish_gpu_done"
touch "$MARKER_DIR/fish_all_done"
log "all steps complete, marker $MARKER_DIR/fish_all_done"
