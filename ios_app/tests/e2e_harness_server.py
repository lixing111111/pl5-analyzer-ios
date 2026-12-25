#!/usr/bin/env python3
"""Local HTTP test harness mirroring Swift LocalHTTPServer for offline Pyodide E2E tests."""

from __future__ import annotations

import argparse
import json
import mimetypes
import shutil
import tempfile
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

IOS_DIR = Path(__file__).resolve().parents[1]
RESOURCES_DIR = IOS_DIR / "Resources"

MIME_OVERRIDES = {
    ".wasm": "application/wasm",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".html": "text/html; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".py": "text/plain; charset=utf-8",
    ".whl": "application/octet-stream",
    ".zip": "application/octet-stream",
}

ALLOWED_DATA_FILES = {
    "pl5_history.json",
    "pl5_history.csv",
    "pl5_history_full.json",
    "pl5_history_full.csv",
}

MOCK_ONLINE_XML = (
    '<?xml version="1.0" encoding="utf-8"?>'
    "<xml>"
    '<row expect="26355" opencode="4,7,1,9,2" opentime="2026-12-26 21:25:00"/>'
    '<row expect="26354" opencode="8,2,6,0,5" opentime="2026-12-25 21:25:00"/>'
    "</xml>"
).encode("utf-8")


class HarnessServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], sandbox_dir: Path) -> None:
        super().__init__(server_address, HarnessHandler)
        self.sandbox_dir = sandbox_dir
        self.upstream_mode = "ok"  # "ok" | "offline" | "corrupt"


class HarnessHandler(BaseHTTPRequestHandler):
    server: HarnessServer

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        pass

    def _send(self, body: bytes, content_type: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            self._send(b"Not Found", "text/plain; charset=utf-8", 404)
            return
        ext = path.suffix.lower()
        ctype = MIME_OVERRIDES.get(ext) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self._send(path.read_bytes(), ctype, 200)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._serve_file(RESOURCES_DIR / "web" / "index.html")
            return
        if path.startswith("/ios/data/"):
            fname = path[len("/ios/data/") :]
            if fname not in ALLOWED_DATA_FILES:
                self._send(b"Forbidden", "text/plain; charset=utf-8", 403)
                return
            self._serve_file(self.server.sandbox_dir / fname)
            return
        if path == "/ios/fetch-upstream":
            mode = self.server.upstream_mode
            if mode == "ok":
                self._send(MOCK_ONLINE_XML, "application/xml; charset=utf-8", 200)
            elif mode == "corrupt":
                self._send(b"<html>502 Bad Gateway</html>", "text/html; charset=utf-8", 200)
            else:
                self._send(b"Offline mode simulated", "text/plain; charset=utf-8", 503)
            return
        if path.startswith("/ios/"):
            rel = path[len("/ios/") :]
            self._serve_file(RESOURCES_DIR / "web" / rel)
            return
        if path.startswith("/pyodide/"):
            rel = path[len("/pyodide/") :]
            self._serve_file(RESOURCES_DIR / "pyodide" / rel)
            return
        if path.startswith("/pl5_python/"):
            rel = path[len("/pl5_python/") :]
            self._serve_file(RESOURCES_DIR / "pl5_python" / rel)
            return
        if path == "/__harness/sandbox":
            info = {}
            for fname in sorted(ALLOWED_DATA_FILES):
                p = self.server.sandbox_dir / fname
                if p.is_file():
                    info[fname] = p.stat().st_size
            full_json = json.loads((self.server.sandbox_dir / "pl5_history_full.json").read_text("utf-8"))
            hist_json = json.loads((self.server.sandbox_dir / "pl5_history.json").read_text("utf-8"))
            payload = {
                "files": info,
                "latest_90": hist_json[0]["issue"] if hist_json else None,
                "latest_full": full_json[0]["issue"] if full_json else None,
                "full_count": len(full_json),
            }
            self._send(json.dumps(payload).encode("utf-8"), "application/json", 200)
            return
        self._send(b"Not Found", "text/plain; charset=utf-8", 404)

    def do_PUT(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if not path.startswith("/ios/data/"):
            self._send(b"Not Found", "text/plain; charset=utf-8", 404)
            return
        fname = path[len("/ios/data/") :]
        if fname not in ALLOWED_DATA_FILES:
            self._send(b"Forbidden", "text/plain; charset=utf-8", 403)
            return
        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length) if length > 0 else b""
        target = self.server.sandbox_dir / fname
        tmp = target.with_name(f".{fname}.tmp")
        tmp.write_bytes(body)
        tmp.replace(target)
        self._send(b'{"ok":true}', "application/json", 200)

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/ios/data/batch":
            length = int(self.headers.get("Content-Length") or "0")
            if length <= 0:
                self._send(b"Empty batch", "text/plain; charset=utf-8", 400)
                return
            files = json.loads(self.rfile.read(length).decode("utf-8"))
            if not isinstance(files, dict) or not files:
                self._send(b"Invalid batch", "text/plain; charset=utf-8", 400)
                return
            for fname, content in files.items():
                if fname not in ALLOWED_DATA_FILES or not isinstance(content, str) or not content:
                    self._send(b"Forbidden or empty entry", "text/plain; charset=utf-8", 400)
                    return
            tmps = []
            for fname, content in files.items():
                target = self.server.sandbox_dir / fname
                tmp = target.with_name(f".{fname}.batch.tmp")
                tmp.write_bytes(content.encode("utf-8"))
                tmps.append((tmp, target))
            for tmp, target in tmps:
                tmp.replace(target)
            self._send(b'{"ok":true}', "application/json", 200)
            return
        if path == "/__harness/mode":
            length = int(self.headers.get("Content-Length") or "0")
            body = json.loads((self.rfile.read(length) if length > 0 else b"{}").decode("utf-8"))
            self.server.upstream_mode = body.get("mode", "ok")
            self._send(json.dumps({"mode": self.server.upstream_mode}).encode("utf-8"), "application/json", 200)
            return
        self._send(b"Not Found", "text/plain; charset=utf-8", 404)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=0)
    args = parser.parse_args()

    sandbox_dir = Path(tempfile.mkdtemp(prefix="pl5_ios_e2e_sandbox_"))
    for fname in ALLOWED_DATA_FILES:
        shutil.copy2(RESOURCES_DIR / "pl5_data" / fname, sandbox_dir / fname)

    srv = HarnessServer(("127.0.0.1", args.port), sandbox_dir)
    port = srv.server_address[1]
    print(json.dumps({"port": port, "sandbox": str(sandbox_dir)}), flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        shutil.rmtree(sandbox_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
