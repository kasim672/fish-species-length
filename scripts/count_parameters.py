"""Count parameters of the frozen backbones and of MobileSAM (CPU only, no data needed).

    HF_HUB_OFFLINE=1 python scripts/count_parameters.py --out results/benchmarks/model_parameters.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))


def count(module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="results/benchmarks/model_parameters.json")
    a = ap.parse_args()
    from src.species.backbones import BACKBONES, load_backbone

    rows = []
    for name in BACKBONES:
        bb = load_backbone(name, device="cpu")
        visual = getattr(bb.model, "visual", None)
        rows.append({
            "name": name,
            "checkpoint": BACKBONES[name]["id"],
            "total_parameters": count(bb.model),
            "image_encoder_parameters": count(visual) if visual is not None else count(bb.model),
            "feature_dim": bb.dim,
            "input_size": bb.input_size,
        })
    try:
        from src.size.segment_sam import MobileSamSegmenter
        seg = MobileSamSegmenter(device="cpu")
        model = getattr(seg, "model", None) or getattr(getattr(seg, "predictor", None), "model", None)
        if model is not None:
            rows.append({"name": "mobile_sam", "checkpoint": "mobile_sam.pt (vit_t)",
                         "total_parameters": count(model),
                         "image_encoder_parameters": count(model.image_encoder),
                         "feature_dim": None, "input_size": 1024})
    except Exception as exc:  # weights or vendored code may be absent
        print("MobileSAM skipped:", exc, file=sys.stderr)
    out = REPO / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
