#!/usr/bin/env python
"""Download the datasets listed in configs/data.yaml with the checked downloader in src/common/download.py.

Usage:
    python scripts/download_data.py list
    python scripts/download_data.py fetch deepfish_market [--only NAME ...]
    python scripts/download_data.py verify deepfish_market
    python scripts/download_data.py fetch-vendor      # MobileSAM source and weights (about 41 MB)
    python scripts/download_data.py verify-vendor
    python scripts/download_data.py extract deepfish_market   # optional; the code reads the zip archives directly

Each file is streamed to a .part file, checked against the byte count and the MD5 (data files)
or SHA-256 (MobileSAM files) given in the configuration, and renamed only when the checks pass.
Zenodo answers 403 to browser-style User-Agent strings, so the downloader sends 'curl/8.5.0'.
Set FISH_DOWNLOAD_LOG to a file path to append one provenance line per download.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from src.common.download import DownloadError, download  # noqa: E402

MAX_ATTEMPTS = 3
USER_AGENT = "curl/8.5.0"


def load_config(path: Path = REPO / "configs" / "data.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch_one(url: str, out: Path, *, expected_bytes: int | None = None,
               md5: str | None = None, sha256: str | None = None) -> int:
    """Download one file with the in-repository downloader. Returns 0 on success, 1 on failure."""
    try:
        download(url, out, expected_bytes=expected_bytes, md5=md5, sha256=sha256, user_agent=USER_AGENT)
    except (DownloadError, OSError) as e:
        print(f"download failed: {e}", file=sys.stderr)
        return 1
    return 0


def verify_file(path: Path, expected_bytes: int, expected_md5: str) -> tuple[bool, str]:
    if not path.exists():
        return False, "missing"
    if path.stat().st_size != expected_bytes:
        return False, f"size {path.stat().st_size} != {expected_bytes}"
    got = md5_of(path)
    return (got == expected_md5), ("ok" if got == expected_md5 else f"md5 {got} != {expected_md5}")


def cmd_fetch(cfg: dict, name: str, only: list[str] | None) -> int:
    ds = cfg["datasets"][name]
    raw = REPO / ds["raw_dir"]
    for item in ds["files"]:
        if only and item["name"] not in only:
            continue
        out = raw / item["name"]
        ok, msg = verify_file(out, item["bytes"], item["md5"])
        if ok:
            print(f"skip {item['name']} (already verified)")
            continue
        for attempt in range(1, MAX_ATTEMPTS + 1):
            code = _fetch_one(item["url"], out, expected_bytes=item["bytes"], md5=item["md5"])
            if code != 0:
                print(f"{item['name']} attempt {attempt}: download failed", file=sys.stderr)
                continue
            ok, msg = verify_file(out, item["bytes"], item["md5"])
            print(f"{item['name']} attempt {attempt}: {msg}")
            if ok:
                break
            out.unlink(missing_ok=True)
        else:
            return 2
    return 0


def cmd_verify(cfg: dict, name: str) -> int:
    ds = cfg["datasets"][name]
    bad = 0
    for item in ds["files"]:
        ok, msg = verify_file(REPO / ds["raw_dir"] / item["name"], item["bytes"], item["md5"])
        print(f"{item['name']}: {msg}")
        bad += 0 if ok else 1
    return 1 if bad else 0


def cmd_extract(cfg: dict, name: str) -> int:
    ds = cfg["datasets"][name]
    raw = REPO / ds["raw_dir"]
    dest = raw / "images"
    dest.mkdir(exist_ok=True)
    for item in ds["files"]:
        if not item["name"].endswith(".zip"):
            continue
        z = raw / item["name"]
        if not z.exists():
            print(f"missing {z.name}, skipped")
            continue
        with zipfile.ZipFile(z) as zf:
            for member in zf.namelist():
                target = (dest / Path(member).name)
                if member.endswith("/") or target.exists():
                    continue
                target.write_bytes(zf.read(member))
        print(f"extracted {z.name}")
    return 0


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_vendor(cfg: dict, fetch: bool) -> int:
    """Fetch (or only verify) the MobileSAM source and weights listed under ``vendor`` in configs/data.yaml."""
    bad = 0
    for item in cfg["vendor"]["mobile_sam"]["files"]:
        out = REPO / item["dest"]
        if fetch and not (out.exists() and sha256_of(out) == item["sha256"]):
            out.unlink(missing_ok=True)
            code = _fetch_one(item["url"], out, sha256=item["sha256"])
            if code != 0:
                print(f"download of {item['dest']} failed with exit code {code}", file=sys.stderr)
                return code
        ok = out.exists() and sha256_of(out) == item["sha256"]
        print(f"{item['dest']}: {'ok' if ok else 'missing or SHA-256 mismatch'}")
        bad += 0 if ok else 1
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    sub.add_parser("fetch-vendor", help="download MobileSAM source and weights, check SHA-256")
    sub.add_parser("verify-vendor", help="check SHA-256 of MobileSAM files already on disk")
    for c in ("fetch", "verify", "extract"):
        p = sub.add_parser(c)
        p.add_argument("dataset")
        if c == "fetch":
            p.add_argument("--only", nargs="*")
    a = ap.parse_args(argv)
    cfg = load_config()
    if a.cmd == "list":
        for k, v in cfg["datasets"].items():
            if "files" not in v:  # fetched with a repository downloader, see docs/data_card.md
                print(f"{k}: {v['title']} ({v['licence']}), not fetched by this script")
                continue
            total = sum(f["bytes"] for f in v["files"]) / 1e6
            print(f"{k}: {v['title']} ({v['licence']}), {total:.0f} MB in {len(v['files'])} files")
        return 0
    if a.cmd in ("fetch-vendor", "verify-vendor"):
        return cmd_vendor(cfg, a.cmd == "fetch-vendor")
    if a.cmd == "fetch":
        return cmd_fetch(cfg, a.dataset, a.only)
    if a.cmd == "verify":
        return cmd_verify(cfg, a.dataset)
    return cmd_extract(cfg, a.dataset)


if __name__ == "__main__":
    sys.exit(main())
