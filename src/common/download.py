"""Small checked downloader used by scripts/download_data.py.

Streams a URL to ``<dest>.part``, checks the byte count and an optional MD5 or SHA-256
checksum, and renames the file to ``dest`` only when every check passes. Set the
environment variable named in ``LOG_ENV`` to a file path to append one provenance line
per completed download. Without that variable nothing is logged.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_USER_AGENT = "curl/8.5.0"
LOG_ENV = "FISH_DOWNLOAD_LOG"
CHUNK = 1 << 20


class DownloadError(RuntimeError):
    """Raised when a download fails a size or checksum check."""


def file_digest(path: Path, algorithm: str) -> str:
    h = hashlib.new(algorithm)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK), b""):
            h.update(chunk)
    return h.hexdigest()


def _checksum_spec(md5: str | None, sha256: str | None) -> tuple[str, str] | None:
    if md5 and sha256:
        raise ValueError("give either md5 or sha256, not both")
    if sha256:
        return "sha256", sha256.lower()
    if md5:
        return "md5", md5.lower()
    return None


def download(
    url: str,
    dest: str | Path,
    *,
    expected_bytes: int | None = None,
    md5: str | None = None,
    sha256: str | None = None,
    max_bytes: int | None = None,
    user_agent: str = DEFAULT_USER_AGENT,
    timeout: float = 60.0,
) -> Path:
    """Download ``url`` to ``dest`` and return ``dest``. Raises DownloadError on any mismatch."""
    dest = Path(dest)
    spec = _checksum_spec(md5, sha256)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    limit = max_bytes if max_bytes is not None else expected_bytes
    req = urllib.request.Request(url, headers={"User-Agent": user_agent})
    received = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(part, "wb") as out:
            declared = resp.headers.get("Content-Length")
            if max_bytes is not None and declared and int(declared) > max_bytes:
                raise DownloadError(f"{url}: declared size {declared} exceeds the cap of {max_bytes} bytes")
            for chunk in iter(lambda: resp.read(CHUNK), b""):
                received += len(chunk)
                if limit is not None and received > limit:
                    raise DownloadError(f"{url}: more than {limit} bytes received, download stopped")
                out.write(chunk)
        if expected_bytes is not None and received != expected_bytes:
            raise DownloadError(f"{url}: received {received} bytes, expected {expected_bytes}")
        digest = None
        if spec:
            digest = file_digest(part, spec[0])
            if digest != spec[1]:
                raise DownloadError(f"{url}: {spec[0]} {digest} does not match expected {spec[1]}")
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    os.replace(part, dest)
    _log(url, dest, received, spec[0] if spec else None, digest)
    return dest


def _log(url: str, dest: Path, size: int, algorithm: str | None, digest: str | None) -> None:
    log_path = os.environ.get(LOG_ENV)
    if not log_path:
        return
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    line = "\t".join([stamp, url, str(dest), str(size), f"{algorithm or ''}:{digest or ''}"])
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
