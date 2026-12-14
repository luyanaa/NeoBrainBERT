import hashlib
import io
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from neobert.eeg.acquire import AcquisitionError
from neobert.eeg.remote_zip import download_member, zip_index


def test_zip_range_selection_crc_and_directory_pin(tmp_path):
    contents = io.BytesIO()
    signal = bytes(range(241)) * 1000
    with zipfile.ZipFile(contents, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("normal/eval/101.edf", b"held out")
        member = zipfile.ZipInfo("normal/train/102.edf")
        member.extra = b"\xfa\xce\x04\x00abcd"
        archive.writestr(member, signal, compress_type=zipfile.ZIP_DEFLATED)
        archive.writestr("normal/train/102.txt", b"side notes")
    data = bytearray(contents.getvalue())
    directory = data.index(b"PK\x01\x02")
    first, end = [info.header_offset for info in archive.infolist()[1:]]
    ranges = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            start, stop = map(int, self.headers["Range"].removeprefix("bytes=").split("-"))
            ranges.append((start, stop + 1))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{stop}/{len(data)}")
            self.send_header("Content-Length", str(stop + 1 - start))
            self.end_headers()
            self.wfile.write(data[start:stop + 1])

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            cfg = dict(url=f"http://127.0.0.1:{server.server_port}/nmt.zip",
                       directory_sha256=hashlib.sha256(data[directory:]).hexdigest(),
                       archive_size=len(data), directory_bytes=len(data) - directory,
                       member_pattern=r"normal/train/\d+\.edf", suffixes=[".edf"])
            entry, = zip_index(cfg)
            assert ranges == [(directory, len(data))]
            dest = tmp_path / "102.edf"
            progress = []
            download_member(entry, dest, progress=progress.append)
            assert dest.read_bytes() == signal and sum(progress) == end - first
            assert download_member(entry, dest)["skipped"]
            assert ranges == [(directory, len(data)), (first, end)]
            dest.write_bytes(bytes(len(signal)))
            dest.with_name("102.edf.part").write_bytes(b"aborted")
            data[end - 5] ^= 1
            with pytest.raises(AcquisitionError):
                download_member(entry, dest)
            assert not dest.exists()
            assert not dest.with_name("102.edf.part").exists()
            data[directory + 3] ^= 1
            with pytest.raises(AcquisitionError, match="SHA-256"):
                zip_index(cfg)
        finally:
            server.shutdown()
            t.join(timeout=3)
