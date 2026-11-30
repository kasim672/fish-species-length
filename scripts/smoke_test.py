#!/usr/bin/env python
"""Plumbing check on a handful of real samples. It prints shapes, counts and run times only.

No accuracy or error value is printed or saved: eight samples cannot support one.

    flock -w 1200 /tmp/s2_gpu.lock -c 'HF_HUB_OFFLINE=1 python scripts/smoke_test.py --stage all'
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.registry import class_names, get_dataset  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
N = 8


def timed(label):
    class _T:
        def __enter__(self):
            self.t = time.perf_counter()
            return self

        def __exit__(self, *a):
            print(f"  [{label}] {time.perf_counter() - self.t:.1f} s")
    return _T()


def crops(split: str, n: int = N):
    ds = get_dataset("deepfish_market", split)
    step = max(1, len(ds) // n)
    return [ds[i] for i in range(0, step * n, step)][:n]


def stage_features():
    from src.species.backbones import BACKBONES, extract_batch, load_backbone
    items = crops("train")
    feats = {}
    for name in BACKBONES:
        with timed(f"features {name}"):
            bb = load_backbone(name, DEVICE, "pad")
            x = torch.stack([bb.transform(img) for img, _, _ in items])
            f = extract_batch(bb, x).numpy()
            feats[name] = f
            print(f"{name}: shape {f.shape}, finite {bool(np.isfinite(f).all())}")
            del bb
            torch.cuda.empty_cache()
    return feats, [y for _, y, _ in items]


def stage_zeroshot():
    import open_clip
    from src.species.backbones import extract_batch, load_backbone
    from src.species.prompts import taxon_from_dict
    from src.species.zeroshot import build_text_classifier, zero_shot_predict
    names = class_names("deepfish_market")
    taxa_cfg = yaml.safe_load(open("configs/species_taxa.yaml"))
    taxa = [taxon_from_dict({"scientific": n, **taxa_cfg.get(n, {})}) for n in names]
    items = crops("test")
    with timed("zero-shot bioclip, 8 crops"):
        bb = load_backbone("bioclip", DEVICE, "pad")
        model, _, _ = open_clip.create_model_and_transforms("hf-hub:imageomics/bioclip")
        tok = open_clip.get_tokenizer("hf-hub:imageomics/bioclip")
        with torch.no_grad():
            text = build_text_classifier(model.encode_text, tok, taxa)
        f = extract_batch(bb, torch.stack([bb.transform(i) for i, _, _ in items])).numpy()
        pred = zero_shot_predict(f, text)
    print(f"zero-shot: text matrix {tuple(text.shape)}, {len(pred)} predictions, labels in range {bool(((pred >= 0) & (pred < len(names))).all())}")


def stage_kshot(feats, labels):
    from src.species.classifiers import make_classifier
    f = feats["dinov2_s"]
    y = np.asarray(labels)
    n_cls = len(class_names("deepfish_market"))
    with timed("k-shot fit on 8 crops"):
        for name in ("ncm", "logreg", "knn"):
            clf = make_classifier(name, n_cls, seed=0).fit(f, y)
            p = clf.predict(f)
            print(f"{name}: fitted on {len(y)} crops, {len(np.unique(y))} classes present, {len(p)} predictions")


def stage_length():
    from src.size.segment_sam import MobileSamSegmenter
    from src.size.tray import measure_tray
    ds = get_dataset("deepfish_market", "train", crop=False)
    by_pic = {}
    for r in ds.records:
        if r["length_cm"] is not None:
            by_pic.setdefault(r["file_name"], []).append(ds._meta(r))
    pics = sorted(by_pic)[:3]
    seg = MobileSamSegmenter(DEVICE)
    with timed("length pipeline, 3 tray pictures"):
        for pic in pics:
            img = ds.store.open(pic)
            rows = measure_tray(img, by_pic[pic], seg)
            print(f"{pic}: {len(by_pic[pic])} labelled fish, {len(rows)} measured")


def stage_perturb():
    from src.robustness import PERTURBATIONS, apply_perturbation
    img = crops("train", 1)[0][0]
    with timed("perturbation suite, 1 crop"):
        n = 0
        for p in PERTURBATIONS:
            if p == "background_replacement":
                continue  # needs a foreground mask; the tray data have none
            for s in (1, 3, 5):
                out = apply_perturbation(img, p, s, 0)
                assert out.size == img.size
                n += 1
        print(f"{n} perturbed images produced ({len(PERTURBATIONS)} perturbations; background_replacement skipped, no mask)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "zeroshot", "features", "kshot", "length", "perturb"])
    a = ap.parse_args()
    t0 = time.perf_counter()
    if a.stage in ("all", "perturb"):
        stage_perturb()
    if a.stage in ("all", "features", "kshot"):
        feats, labels = stage_features()
        if a.stage in ("all", "kshot"):
            stage_kshot(feats, labels)
    if a.stage in ("all", "zeroshot"):
        stage_zeroshot()
    if a.stage in ("all", "length"):
        stage_length()
    print(f"total {time.perf_counter() - t0:.1f} s on {DEVICE}")
