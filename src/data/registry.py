"""Dataset registry: ``get_dataset``, ``class_names``, ``make_kshot_subsets`` and split building.

    from src.data.registry import get_dataset, class_names
    ds = get_dataset("deepfish_market", "train", root="data")
    image, label, meta = ds[0]

Build the split files once the data are on disk:

    python -m src.data.registry build deepfish_market --root data
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Iterator

import yaml
from PIL import Image
from torch.utils.data import Dataset

from src.data import autofish as _autofish
from src.data import deepfish_market as _deepfish
from src.data.crop_cache import CropCache, cache_dir, crop_box
from src.data.dirstore import DirImageStore
from src.data.zipstore import ZipImageStore
from src.data.splits import make_kshot_subsets, stratified_group_split

__all__ = ["get_dataset", "class_names", "make_kshot_subsets", "build_splits", "list_datasets", "FishDataset"]

REPO = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
SUPPORTED = {"deepfish_market": _deepfish, "autofish": _autofish}
SPLIT_VERSION = 1


def list_datasets() -> list[str]:
    return sorted(SUPPORTED)


def _check_name(name: str) -> None:
    if name not in SUPPORTED:
        raise KeyError(f"unknown dataset {name!r}; available: {list_datasets()}")


def _root(root: str | Path) -> Path:
    p = Path(root)
    if p.is_absolute() or p.exists():
        return p
    return REPO / p


def _make_store(name: str, raw: Path):
    """Picture store of a dataset: zip archives for the market trays, loose PNG files for AutoFish."""
    return DirImageStore(raw) if name == "autofish" else ZipImageStore(raw)


def default_split_config(name: str | None = None) -> dict:
    with open(REPO / "configs" / "data.yaml") as f:
        cfg = yaml.safe_load(f)
    s = {**cfg["split"], **cfg["datasets"].get(name, {}).get("split", {})}
    return {"seed": s["seed"], "fractions": s["fractions"],
            "min_instances_per_species": s["min_instances_per_species"],
            "min_train_per_species": s.get("min_train_per_species", 0),
            "exclude_species": s.get("exclude_species", []),
            "ks": s["kshot"]["ks"], "kshot_seeds": s["kshot"]["seeds"]}


def _split_path(name: str, root: Path) -> Path:
    return root / "splits" / f"{name}_split.json"


def _kshot_path(name: str, root: Path) -> Path:
    return root / "splits" / f"{name}_kshot.json"


def _load_split(name: str, root: Path) -> dict:
    path = _split_path(name, root)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download the data (scripts/download_data.py) and run "
            f"'python -m src.data.registry build {name}' (function build_splits).")
    return json.loads(path.read_text())


def class_names(name: str, root: str | Path = "data") -> list[str]:
    """Class names in label order (sorted scientific names)."""
    _check_name(name)
    return list(_load_split(name, _root(root))["classes"])


def split_size(name: str, split: str, root: str | Path = "data") -> int:
    """Number of instances in a split, read from the split file."""
    _check_name(name)
    return len(_load_split(name, _root(root))["annotation_ids"][split])


class FishDataset(Dataset):
    """Items are ``(PIL.Image, label:int, meta:dict)``. By default the image is the fish bounding box
    (plus ``margin``) cropped from the tray picture."""

    def __init__(self, records: list[dict], classes: list[str], store: ZipImageStore,
                 transform: Callable | None = None, crop: bool = True, margin: float = 0.05,
                 crop_cache: CropCache | None = None):
        if crop_cache is not None and not crop:
            raise ValueError("the crop cache holds cropped images; use crop=True")
        self.crop_cache = crop_cache
        self.records = records
        self.classes = classes
        self.store = store
        self.transform = transform
        self.crop = crop
        self.margin = margin
        index = {c: i for i, c in enumerate(classes)}
        self.labels = [index[r["species"]] for r in records]

    def __len__(self) -> int:
        return len(self.records)

    def meta_iter(self) -> Iterator[dict]:
        """Metadata for every item without opening any image."""
        for r in self.records:
            yield self._meta(r)

    def _meta(self, r: dict) -> dict:
        meta = {k: v for k, v in r.items() if k not in ("annotation_id", "file_name")}
        meta["image_id"] = f"{r['tray']}#{r['annotation_id']}"
        meta["image_file"] = r["file_name"]
        return meta

    def _open(self, r: dict) -> Image.Image:
        if self.crop_cache is not None:
            return self.crop_cache.get(r["annotation_id"])
        img = self.store.open(r["file_name"])
        if self.crop:
            img = img.crop(crop_box(img.width, img.height, r["bbox"], self.margin))
        return img

    def __getitem__(self, i: int):
        r = self.records[i]
        img = self._open(r)
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i], self._meta(r)


def get_dataset(name: str, split: str, root: str | Path = "data", transform: Callable | None = None,
                crop: bool = True, margin: float = 0.05, crop_cache: bool | str | Path | None = None) -> FishDataset:
    """``split`` is 'train', 'val', 'test' or 'all' (the union of the three).

    ``crop_cache``: None reads and crops the tray picture on every access. True uses the cache under
    ``<root>/cache/crops`` (built with ``python -m src.data.crop_cache build``); a path uses that cache folder.
    """
    _check_name(name)
    if split not in (*SPLITS, "all"):
        raise KeyError(f"unknown split {split!r}; use one of {(*SPLITS, 'all')}")
    root = _root(root)
    info = _load_split(name, root)
    wanted = set(info["annotation_ids"][split]) if split != "all" else {
        i for s in SPLITS for i in info["annotation_ids"][s]}
    raw = root / "raw" / name
    records = [r for r in SUPPORTED[name].load_records(raw) if r["annotation_id"] in wanted]
    records = [{**r, "species": r["species"]} for r in records]
    cache = None
    if crop_cache:
        if split == "all":
            raise ValueError("the crop cache is kept per split; use 'train', 'val' or 'test'")
        cache = CropCache(cache_dir(root, name, margin, split) if crop_cache is True else crop_cache)
    return FishDataset(records, info["classes"], _make_store(name, raw), transform, crop, margin, cache)


def build_splits(name: str, root: str | Path = "data", cfg: dict | None = None) -> dict:
    """Write ``data/splits/<name>_split.json`` and ``<name>_kshot.json``.

    Only instances whose tray picture is present in ``raw/<name>/images`` are used, so the split
    describes the subset that was actually downloaded. Items are grouped by tray picture.
    """
    _check_name(name)
    root = _root(root)
    cfg = {**default_split_config(name), **(cfg or {})}
    raw = root / "raw" / name
    present = _make_store(name, raw).names()
    if not present:
        raise FileNotFoundError(f"no pictures under {raw}; run scripts/download_data.py fetch (market trays) or see docs/data_card.md (AutoFish)")
    records = [r for r in SUPPORTED[name].load_records(raw) if r["file_name"] in present
               and r["species"] not in set(cfg["exclude_species"])]
    counts: dict[str, int] = {}
    for r in records:
        counts[r["species"]] = counts.get(r["species"], 0) + 1
    classes = sorted(s for s, n in counts.items() if n >= cfg["min_instances_per_species"])
    min_train = cfg.get("min_train_per_species", 0)
    while True:
        kept = [r for r in records if r["species"] in classes]
        if not kept:
            raise ValueError("no instances left after filtering")
        index = {c: i for i, c in enumerate(classes)}
        labels = [index[r["species"]] for r in kept]
        groups = [r.get("split_group", r["tray"]) for r in kept]
        part = stratified_group_split(labels, groups, cfg["fractions"], cfg["seed"])
        train_n = {c: sum(1 for i in part["train"] if labels[i] == index[c]) for c in classes}
        short = [c for c in classes if train_n[c] < min_train]
        if not short:
            break
        classes = [c for c in classes if c not in short]  # protocol: at least 25 + 5 training images
    dropped = {s: n for s, n in sorted(counts.items()) if s not in classes}
    records = kept
    ann_ids = {p: [records[i]["annotation_id"] for i in idx] for p, idx in part.items()}
    trays = {p: sorted({records[i]["tray"] for i in idx}) for p, idx in part.items()}
    per_class = {p: {classes[c]: sum(1 for i in idx if labels[i] == c) for c in range(len(classes))}
                 for p, idx in part.items()}
    info = {
        "version": SPLIT_VERSION, "dataset": name, "classes": classes,
        "n_instances": len(records), "n_trays": len({r["tray"] for r in records}),
        "counts": {p: len(v) for p, v in ann_ids.items()},
        "per_class_counts": per_class, "dropped_species_below_min": dropped, "n_images_with_pictures": len(present),
        "config": {k: cfg[k] for k in ("seed", "fractions", "min_instances_per_species", "min_train_per_species", "exclude_species")},
        "grouping": ("specimen (all pictures of one fish share a partition)" if name == "autofish"
                     else "tray picture (all fish of one tray share a partition)"),
        "annotation_ids": ann_ids, "trays": trays,
    }
    _split_path(name, root).parent.mkdir(parents=True, exist_ok=True)
    _split_path(name, root).write_text(json.dumps(info, separators=(",", ":")))

    train_labels = [labels[i] for i in part["train"]]
    kshot = make_kshot_subsets(train_labels, ks=cfg["ks"], seeds=cfg["kshot_seeds"])
    kshot.update({"dataset": name, "refers_to": "positions in the 'train' split, in annotation_id order",
                  "train_annotation_ids": ann_ids["train"]})
    _kshot_path(name, root).write_text(json.dumps(kshot, separators=(",", ":")))
    return info


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build fixed splits and k-shot subsets.")
    ap.add_argument("action", choices=["build", "classes"])
    ap.add_argument("dataset")
    ap.add_argument("--root", default="data")
    a = ap.parse_args(argv)
    if a.action == "build":
        info = build_splits(a.dataset, a.root)
        print(json.dumps({k: info[k] for k in ("n_instances", "n_trays", "counts")}), f"classes={len(info['classes'])}")
    else:
        print("\n".join(class_names(a.dataset, a.root)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
