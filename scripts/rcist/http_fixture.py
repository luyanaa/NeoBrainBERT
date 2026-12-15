"""Fault-injectable HTTP fixture server for acquisition protocol tests.

A single-process threaded server exposing:
  /files/<name>           static content with full Range support (206/Content-Range)
  /zip/<name>             ZIP archive member bytes, Range-enabled
  /control                POST JSON to arm faults (not part of the tested surface)

Fault knobs (per path or global):
  truncate_after=N        close connection after N bytes of a response
  status_sequence=[...]   force status codes in order, then resume normal
  permanent_status=CODE   always respond CODE (e.g. 403/404)
  ignore_range=true       respond 200 with full body to Range requests (protocol violation)
  bad_content_range=true  send malformed Content-Range header
  revision=N              serve generation-N content for the same logical path

The fixture is deliberately deterministic: fault state changes only through
/control, never randomly, so test outcomes are reproducible.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


class FixtureState:
    def __init__(self):
        self.lock = threading.Lock()
        self.faults = {}          # path -> fault dict
        self.content = {}         # path -> bytes
        self.revisions = {}       # path -> list of content versions
        self.request_log = []

    def set_content(self, path, data: bytes, revision: int = 0):
        with self.lock:
            self.revisions.setdefault(path, []).append(data)
            self.content[path] = data

    def get_fault(self, path):
        with self.lock:
            return dict(self.faults.get(path, {}))

    def arm(self, path, **fault):
        with self.lock:
            self.faults[path] = fault

    def clear(self, path=None):
        with self.lock:
            if path is None:
                self.faults.clear()
            else:
                self.faults.pop(path, None)


STATE = FixtureState()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _log(self, extra=""):
        STATE.request_log.append({
            "path": self.path, "range": self.headers.get("Range"),
            "if_range": self.headers.get("If-Range"), "extra": extra,
        })

    def do_POST(self):
        if self.path == "/control":
            n = int(self.headers.get("Content-Length", 0))
            cmd = json.loads(self.rfile.read(n) or b"{}")
            action = cmd.get("action")
            if action == "arm":
                STATE.arm(cmd["path"], **cmd.get("fault", {}))
            elif action == "clear":
                STATE.clear(cmd.get("path"))
            elif action == "set_content":
                import base64
                STATE.set_content(cmd["path"],
                                  base64.b64decode(cmd["data_b64"]),
                                  cmd.get("revision", 0))
            elif action == "log":
                body = json.dumps(STATE.request_log).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                STATE.request_log.clear()
                return
            self.send_response(204)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self.send_error(404)

    def do_GET(self):
        self._serve(head_only=False)

    def do_HEAD(self):
        self._serve(head_only=True)

    def _serve(self, head_only):
        self._log()
        path = self.path
        fault = STATE.get_fault(path)

        # permanent status wins over everything
        if fault.get("permanent_status"):
            self.send_error(int(fault["permanent_status"]))
            return

        # status sequence: pop one per request until exhausted
        seq = fault.get("status_sequence")
        if seq:
            code = seq.pop(0)
            with STATE.lock:
                STATE.faults[path] = fault
            if code != 200:
                self.send_error(int(code))
                return

        data = STATE.content.get(path)
        if data is None:
            self.send_error(404)
            return

        rev = int(fault.get("revision", 0))
        versions = STATE.revisions.get(path, [data])
        data = versions[min(rev, len(versions) - 1)]

        total = len(data)
        range_header = self.headers.get("Range")
        start, end = 0, total - 1
        is_range = False

        if range_header and not fault.get("ignore_range"):
            try:
                unit, rng = range_header.split("=")
                parts = rng.split("-")
                start = int(parts[0]) if parts[0] else 0
                end = int(parts[1]) if parts[1] else total - 1
                end = min(end, total - 1)
                is_range = True
            except ValueError:
                self.send_error(416)
                return

        body = data[start:end + 1]
        truncate = fault.get("truncate_after")
        if truncate is not None and len(body) > int(truncate):
            body = body[: int(truncate)]
            # signal truncation via premature close: send fewer bytes than promised
            promised = end - start + 1
            self.send_response(206 if is_range else 200)
            self.send_header("Content-Length", str(promised))
            if is_range:
                cr = f"bytes {start}-{end}/{total}"
                if fault.get("bad_content_range"):
                    cr = f"bytes {start}-{end}/0"
                self.send_header("Content-Range", cr)
            self.end_headers()
            if not head_only:
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            self.close_connection = True
            return

        if is_range:
            self.send_response(206)
            cr = f"bytes {start}-{end}/{total}"
            if fault.get("bad_content_range"):
                cr = f"bytes {start}-{end}/99999999"
            self.send_header("Content-Range", cr)
        else:
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", f'"rev{rev}-{total}"')
        self.end_headers()
        if not head_only:
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass


def serve(port=0):
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


if __name__ == "__main__":
    import sys
    server = serve(int(sys.argv[1]) if len(sys.argv) > 1 else 8471)
    print(f"fixture on :{server.server_address[1]}", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
