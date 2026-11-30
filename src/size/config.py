"""Loader for configs/size.yaml."""
from functools import lru_cache
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = REPO_ROOT / "configs" / "size.yaml"


@lru_cache(maxsize=2)
def load_size_config(path: str = str(CONFIG_PATH)) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)
