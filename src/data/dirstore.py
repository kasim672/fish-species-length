"""Read loose picture files from a folder tree, with the same interface as ``ZipImageStore``."""
from __future__ import annotations

from pathlib import Path

from PIL import Image


class DirImageStore:
    """Maps a relative file name such as ``group_01/00001.png`` to a file under ``raw_dir``."""

    def __init__(self, raw_dir: str | Path, pattern: str = "group_*/*.png"):
        self.raw_dir = Path(raw_dir)
        self.index = {p.relative_to(self.raw_dir).as_posix() for p in self.raw_dir.glob(pattern)}

    def __contains__(self, file_name: str) -> bool:
        return file_name in self.index

    def names(self) -> set[str]:
        return set(self.index)

    def open(self, file_name: str) -> Image.Image:
        if file_name not in self.index:
            raise FileNotFoundError(f"{file_name} is not under {self.raw_dir}")
        return Image.open(self.raw_dir / file_name).convert("RGB")
