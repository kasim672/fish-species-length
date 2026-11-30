"""Feature-extraction throughput and peak VRAM on random tensors (at most 30 batches per backbone).

    flock -w 1200 /tmp/s2_gpu.lock -c 'HF_HUB_OFFLINE=1 .venv/bin/python -m src.train.throughput'
Writes results/benchmarks/throughput_species_backbones.json.
"""
from __future__ import annotations

import argparse
import time

import torch

from src.common.io import save_json
from src.species.backbones import BACKBONES, extract_batch, load_backbone


def measure(name: str, batch_size: int = 64, batches: int = 30, warmup: int = 3, amp: bool = False, device: str = "cuda"):
    batches = min(batches, 30)
    bb = load_backbone(name, device)
    x = torch.randn(batch_size, 3, bb.input_size, bb.input_size)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        extract_batch(bb, x, amp)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(batches):
        out = extract_batch(bb, x, amp)
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"backbone": name, "batch_size": batch_size, "batches": batches, "amp_fp16": amp,
           "images_per_s": batch_size * batches / dt, "feature_dim": int(out.shape[1]),
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None,
           "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu"}
    del bb
    if device == "cuda":
        torch.cuda.empty_cache()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--out", default="results/benchmarks/throughput_species_backbones.json")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = [measure(n, a.batch_size, device=dev, amp=amp) for n in BACKBONES for amp in (False, True) if dev == "cuda" or not amp]
    save_json(rows, a.out)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
