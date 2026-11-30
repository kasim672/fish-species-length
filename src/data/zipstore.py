"""Read tray pictures directly from the Zenodo zip archives without extracting them."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from PIL import Image

INDEX_NAME = "zip_index.json"


class ZipImageStore:
    """Maps a picture file name to its archive. The index is cached in ``<raw_dir>/zip_index.json``
    and rebuilt when an archive changes size or modification time."""

    def __init__(self, raw_dir: str | Path, pattern: str = "fish_tray_images*.zip"):
        self.raw_dir = Path(raw_dir)
        self.archives = sorted(self.raw_dir.glob(pattern))
        self.index = self._load_index()
        self._handles: dict[str, zipfile.ZipFile] = {}

    def _signature(self) -> dict:
        return {a.name: [a.stat().st_size, int(a.stat().st_mtime)] for a in self.archives}

    def _load_index(self) -> dict[str, str]:
        cache = self.raw_dir / INDEX_NAME
        sig = self._signature()
        if cache.exists():
            data = json.loads(cache.read_text())
            if data.get("signature") == sig:
                return data["index"]
        index: dict[str, str] = {}
        for a in self.archives:
            with zipfile.ZipFile(a) as zf:
                for member in zf.namelist():
                    if member.lower().endswith(".jpg") and not member.endswith("/"):
                        index[Path(member).name] = a.name + "::" + member
        loose = self.raw_dir / "images"
        if loose.is_dir():  # extracted pictures, used when present (fixtures, manual extraction)
            for f in loose.glob("*.jpg"):
                index.setdefault(f.name, "dir::" + f.name)
        if self.archives and not any(v.startswith("dir::") for v in index.values()):
            cache.write_text(json.dumps({"signature": sig, "index": index}))
        return index

    def __contains__(self, file_name: str) -> bool:
        return file_name in self.index

    def names(self) -> set[str]:
        return set(self.index)

    def _zip(self, name: str) -> zipfile.ZipFile:
        if name not in self._handles:
            self._handles[name] = zipfile.ZipFile(self.raw_dir / name)
        return self._handles[name]

    def open(self, file_name: str) -> Image.Image:
        if file_name not in self.index:
            raise FileNotFoundError(f"{file_name} is not in the picture archives under {self.raw_dir}; run scripts/download_data.py fetch")
        archive, member = self.index[file_name].split("::", 1)
        if archive == "dir":
            return Image.open(self.raw_dir / "images" / member).convert("RGB")
        return Image.open(io.BytesIO(self._zip(archive).read(member))).convert("RGB")

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_handles"] = {}
        return state
