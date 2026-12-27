"""Decode-once crop cache.

Every tray picture is decoded once through the same path as ``FishDataset`` (picture store read, PIL
``.convert('RGB')``). Every instance of that picture is cropped with the same box rule
(``crop_box``) and the crop is stored as raw uint8 RGB, so a cached crop equals the on-the-fly crop
exactly (``np.array_equal``).

Layout, one folder per dataset, margin and split:

    <root>/cache/crops/<dataset>/m<margin>/<split>/crops.u8   concatenated H x W x 3 uint8 arrays
    <root>/cache/crops/<dataset>/m<margin>/<split>/index.json  written last; its presence marks a complete cache

Build:  python -m src.data.crop_cache build deepfish_market --splits train test
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

INDEX_NAME = "index.json"
DATA_NAME = "crops.u8"
CACHE_VERSION = 1


def crop_box(width: int, height: int, bbox, margin: float) -> tuple[int, int, int, int]:
    """Crop box of an instance: the annotated box plus ``margin`` on every side, clipped to the picture."""
    x, y, w, h = bbox
    mx, my = w * margin, h * margin
    return (max(0, int(x - mx)), max(0, int(y - my)),
            min(width, int(x + w + mx)), min(height, int(y + h + my)))


def cache_dir(root: str | Path, dataset: str, margin: float, split: str) -> Path:
    return Path(root) / "cache" / "crops" / dataset / f"m{margin:g}" / split


class CropCache:
    """Read access to one split of the cache. ``get`` returns a PIL RGB image equal to the live crop."""

    def __init__(self, directory: str | Path):
        self.directory = Path(directory)
        index_path = self.directory / INDEX_NAME
        if not index_path.is_file():
            raise FileNotFoundError(f"no complete crop cache at {self.directory} (build it with python -m src.data.crop_cache build)")
        info = json.loads(index_path.read_text())
        self.info = info
        self.entries = {int(k): v for k, v in info["entries"].items()}
        data_path = self.directory / DATA_NAME
        if data_path.stat().st_size != info["total_bytes"]:
            raise ValueError(f"{data_path} has {data_path.stat().st_size} bytes, index says {info['total_bytes']}")
        self._data = np.memmap(data_path, dtype=np.uint8, mode="r") if info["total_bytes"] else np.zeros(0, np.uint8)

    def __contains__(self, annotation_id: int) -> bool:
        return int(annotation_id) in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def array(self, annotation_id: int) -> np.ndarray:
        try:
            offset, h, w = self.entries[int(annotation_id)]
        except KeyError:
            raise KeyError(f"annotation {annotation_id} is not in the crop cache {self.directory}") from None
        return np.array(self._data[offset: offset + h * w * 3]).reshape(h, w, 3)

    def get(self, annotation_id: int) -> Image.Image:
        return Image.fromarray(self.array(annotation_id), "RGB")

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_data"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        p = self.directory / DATA_NAME
        self._data = np.memmap(p, dtype=np.uint8, mode="r") if self.info["total_bytes"] else np.zeros(0, np.uint8)


def is_complete(directory: str | Path, annotation_ids) -> bool:
    """True when the cache at ``directory`` holds exactly the given annotation ids and its data file has the indexed size."""
    d = Path(directory)
    try:
        cache = CropCache(d)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        return False
    return set(cache.entries) == {int(a) for a in annotation_ids}


def build_cache(dataset: str, splits, root: str | Path = "data", margin: float = 0.05,
                limit: int | None = None, overwrite: bool = False, log=print) -> dict:
    """Build the cache for ``splits`` of ``dataset`` in one pass over the pictures.

    ``limit`` keeps only the first N instances of each split (smoke runs). Returns a summary dict.
    """
    from src.data.registry import get_dataset

    t0 = time.time()
    datasets = {s: get_dataset(dataset, s, root=root, crop=True, margin=margin) for s in splits}
    todo: dict[str, list[dict]] = {}
    for s, ds in datasets.items():
        recs = ds.records[:limit] if limit else ds.records
        d = cache_dir(ds_root(root), dataset, margin, s)
        if not overwrite and is_complete(d, [r["annotation_id"] for r in recs]):
            log(f"{s}: complete, skipped")
            continue
        todo[s] = recs
    if not todo:
        return {"dataset": dataset, "built": [], "seconds": 0.0}
    store = next(iter(datasets.values())).store
    by_file: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    for s, recs in todo.items():
        for r in recs:
            by_file[r["file_name"]].append((s, r))
    writers, entries, offsets = {}, {s: {} for s in todo}, {s: 0 for s in todo}
    for s in todo:
        d = cache_dir(ds_root(root), dataset, margin, s)
        d.mkdir(parents=True, exist_ok=True)
        (d / INDEX_NAME).unlink(missing_ok=True)
        writers[s] = open(d / DATA_NAME, "wb")
    try:
        for n, (file_name, items) in enumerate(sorted(by_file.items()), 1):
            img = store.open(file_name)  # same read and .convert('RGB') as FishDataset
            for s, r in items:
                crop = img.crop(crop_box(img.width, img.height, r["bbox"], margin))
                arr = np.asarray(crop.convert("RGB"), dtype=np.uint8)
                h, w = arr.shape[:2]
                writers[s].write(np.ascontiguousarray(arr).tobytes())
                entries[s][int(r["annotation_id"])] = [offsets[s], h, w]
                offsets[s] += h * w * 3
            if n % 50 == 0:
                log(f"{n}/{len(by_file)} pictures")
    finally:
        for f in writers.values():
            f.close()
    for s in todo:
        d = cache_dir(ds_root(root), dataset, margin, s)
        info = {"version": CACHE_VERSION, "dataset": dataset, "split": s, "margin": margin,
                "n": len(entries[s]), "total_bytes": offsets[s], "entries": entries[s]}
        (d / INDEX_NAME).write_text(json.dumps(info, separators=(",", ":")))
    out = {"dataset": dataset, "built": sorted(todo), "pictures_decoded": len(by_file),
           "crops": {s: len(entries[s]) for s in todo}, "bytes": {s: offsets[s] for s in todo},
           "seconds": round(time.time() - t0, 1)}
    log(json.dumps(out))
    return out


def ds_root(root: str | Path) -> Path:
    from src.data.registry import _root

    return _root(root)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["build", "status"])
    ap.add_argument("dataset")
    ap.add_argument("--splits", nargs="+", default=["train", "test"])
    ap.add_argument("--root", default="data")
    ap.add_argument("--margin", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)
    if a.action == "build":
        build_cache(a.dataset, a.splits, a.root, a.margin, a.limit, a.overwrite)
        return 0
    from src.data.registry import get_dataset

    ok = True
    for s in a.splits:
        ds = get_dataset(a.dataset, s, root=a.root, margin=a.margin)
        recs = ds.records[: a.limit] if a.limit else ds.records
        done = is_complete(cache_dir(ds_root(a.root), a.dataset, a.margin, s), [r["annotation_id"] for r in recs])
        print(f"{a.dataset} {s}: {'complete' if done else 'incomplete'}")
        ok &= done
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
