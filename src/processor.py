"""Standalone vision worker: POST a JPEG, get processing time and contour count back.

    python -m src.processor --port 5001

Binds to 127.0.0.1 by default. Set PROCESSOR_AUTH_TOKEN to require Bearer auth
before binding to a non-loopback address such as --host 0.0.0.0.
"""

from __future__ import annotations

import argparse
import hmac
import json
import logging
import os
import signal
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv is optional
    load_dotenv = None

logger = logging.getLogger("VisionWorker")
MAX_BYTES = 5 * 1024 * 1024
MAX_PIXELS = 4096 * 4096


class VisionHandler(BaseHTTPRequestHandler):
    timeout = 10

    def _reply(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)
        except BrokenPipeError:
            pass

    def do_GET(self):
        if self.path == "/health":
            return self._reply(200, {"status": "ok"})
        return self._reply(404, {"error": "not found"})

    def _is_authorized(self) -> bool:
        expected = os.getenv("PROCESSOR_AUTH_TOKEN", "").strip()
        if not expected:
            return True
        auth = self.headers.get("Authorization", "")
        if not auth.startswith("Bearer "):
            return False
        token = auth[len("Bearer ") :].strip()
        return hmac.compare_digest(token, expected)

    def do_POST(self):
        start = time.perf_counter()
        if not self._is_authorized():
            return self._reply(401, {"error": "unauthorized"})
        try:
            length = int(self.headers.get("Content-Length", 0))
        except ValueError:
            return self._reply(400, {"error": "bad Content-Length"})
        if length <= 0 or length > MAX_BYTES:
            return self._reply(400, {"error": f"body must be 1..{MAX_BYTES} bytes"})

        try:
            payload = self.rfile.read(length)
        except TimeoutError:
            return self._reply(408, {"error": "request timeout"})
        except OSError:
            return self._reply(400, {"error": "read error"})
        if len(payload) != length:
            return self._reply(400, {"error": "incomplete body"})
        frame = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return self._reply(400, {"error": "corrupted frame"})
        if frame.shape[0] * frame.shape[1] > MAX_PIXELS:
            return self._reply(400, {"error": f"image exceeds {MAX_PIXELS} pixels"})

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.4), 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        self._reply(
            200,
            {"status": "ok", "proc_ms": round((time.perf_counter() - start) * 1000.0, 2), "contours_found": len(contours)},
        )

    def log_message(self, format, *args):  # keep console quiet
        pass


def make_server(host: str = "127.0.0.1", port: int = 5001) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), VisionHandler)


def _env_port(name: str, default: int) -> int:
    raw = os.getenv(name, str(default))
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc
    if not 1 <= port <= 65535:
        raise ValueError(f"Environment variable {name} must be in 1..65535, got {port}")
    return port


def main() -> None:
    if load_dotenv is not None:
        load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()
    host = args.host or os.getenv("PROCESSOR_HOST", "127.0.0.1")
    if args.port is not None:
        port = args.port
    elif os.getenv("PROCESSOR_PORT", "").strip():
        port = _env_port("PROCESSOR_PORT", 5001)
    elif os.getenv("PORT", "").strip():
        port = _env_port("PORT", 5001)
    else:
        port = 5001
    if not 1 <= port <= 65535:
        parser.error("--port must be in 1..65535")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    if host not in ("127.0.0.1", "localhost", "::1") and not os.getenv("PROCESSOR_AUTH_TOKEN", "").strip():
        logger.warning("Binding to %s without PROCESSOR_AUTH_TOKEN set; endpoint is unauthenticated", host)
    server = make_server(host, port)

    def _handle_sigterm(*_: object) -> None:
        logger.info("Received SIGTERM; shutting down")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    logger.info("Vision worker listening on %s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("Shutting down")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
