import hashlib
import threading
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler

import pytest

from src.common.download import DownloadError, download

PAYLOAD = b"fish-catch-test-payload" * 1000


@pytest.fixture()
def server(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    (root / "f.bin").write_bytes(PAYLOAD)

    class Quiet(SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), partial(Quiet, directory=str(root)))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_port}/f.bin"
    httpd.shutdown()
    httpd.server_close()


def test_md5_and_size_match(server, tmp_path):
    out = download(server, tmp_path / "o" / "f.bin", expected_bytes=len(PAYLOAD),
                   md5=hashlib.md5(PAYLOAD).hexdigest())
    assert out.read_bytes() == PAYLOAD
    assert not (tmp_path / "o" / "f.bin.part").exists()


def test_sha256_match_file_url(tmp_path):
    src = tmp_path / "src.bin"
    src.write_bytes(PAYLOAD)
    out = download(src.as_uri(), tmp_path / "dst.bin", sha256=hashlib.sha256(PAYLOAD).hexdigest())
    assert out.read_bytes() == PAYLOAD


def test_checksum_mismatch_leaves_no_file(server, tmp_path):
    dest = tmp_path / "f.bin"
    with pytest.raises(DownloadError, match="does not match"):
        download(server, dest, md5="0" * 32)
    assert not dest.exists() and not (tmp_path / "f.bin.part").exists()


def test_size_mismatch(server, tmp_path):
    with pytest.raises(DownloadError, match="expected"):
        download(server, tmp_path / "f.bin", expected_bytes=len(PAYLOAD) + 1)
    assert not (tmp_path / "f.bin").exists()


def test_size_cap(server, tmp_path):
    with pytest.raises(DownloadError, match="cap"):
        download(server, tmp_path / "f.bin", max_bytes=100)
    assert not (tmp_path / "f.bin").exists()


def test_both_checksums_rejected(server, tmp_path):
    with pytest.raises(ValueError):
        download(server, tmp_path / "f.bin", md5="a", sha256="b")


def test_provenance_log_is_optional(server, tmp_path, monkeypatch):
    monkeypatch.delenv("FISH_DOWNLOAD_LOG", raising=False)
    download(server, tmp_path / "a.bin")
    log = tmp_path / "prov.tsv"
    monkeypatch.setenv("FISH_DOWNLOAD_LOG", str(log))
    download(server, tmp_path / "b.bin", md5=hashlib.md5(PAYLOAD).hexdigest())
    lines = log.read_text().splitlines()
    assert len(lines) == 1 and server in lines[0]
