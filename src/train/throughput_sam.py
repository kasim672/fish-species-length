"""MobileSAM image-encoder throughput and peak VRAM on random 1x3x1024x1024 tensors (3 warm-up, 20 timed steps).

    flock -w 1200 /tmp/s2_gpu.lock -c 'python -m src.train.throughput_sam'
Writes results/benchmarks/throughput_mobilesam_encoder.json.
"""
from __future__ import annotations

import argparse
import time

import torch

from src.common.io import save_json
from src.size.segment_sam import MobileSamSegmenter


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/benchmarks/throughput_mobilesam_encoder.json")
    ap.add_argument("--steps", type=int, default=20)
    a = ap.parse_args()
    steps = min(a.steps, 30)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    enc = MobileSamSegmenter(dev).predictor.model.image_encoder.eval()
    x = torch.randn(1, 3, 1024, 1024, device=dev)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        for _ in range(3):
            enc(x)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(steps):
            enc(x)
        if dev == "cuda":
            torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    res = {"model": "MobileSAM ViT-Tiny image encoder", "input": [1, 3, 1024, 1024], "timed_steps": steps, "precision": "fp32",
           "ms_per_image": 1000 * dt / steps, "images_per_s": steps / dt,
           "peak_vram_mb": torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None,
           "parameters": sum(p.numel() for p in enc.parameters()),
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "data": "random tensors"}
    save_json(res, a.out)
    print(res)


if __name__ == "__main__":
    main()
