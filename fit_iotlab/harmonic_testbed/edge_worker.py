from __future__ import annotations

import argparse
import json
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler


def compute_kernel(units: float) -> int:
    """
    Portable deterministic CPU kernel.

    One compute unit = 50,000 iterations. The exact same kernel is used for
    calibration and task execution, so server_speed has a physical meaning
    within the experiment.
    """
    iterations = max(1, int(round(float(units) * 50_000)))
    x = 0x12345678
    for i in range(iterations):
        x = ((x ^ (i * 2654435761)) + ((x << 5) & 0xFFFFFFFF) + (x >> 2)) & 0xFFFFFFFF
    return x


def benchmark(duration_s: float = 1.0) -> float:
    units = 0.25
    completed = 0.0
    start = time.perf_counter()
    while time.perf_counter() - start < duration_s:
        compute_kernel(units)
        completed += units
    elapsed = time.perf_counter() - start
    return completed / max(elapsed, 1e-9)


class Handler(BaseHTTPRequestHandler):
    server_version = "HarmonicEdgeWorker/1.0"

    def _send(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(200, {"ok": True})
            return
        if self.path.startswith("/benchmark"):
            t0 = time.perf_counter()
            speed = benchmark(1.0)
            self._send(200, {
                "compute_units_per_s": speed,
                "benchmark_wall_s": time.perf_counter() - t0,
            })
            return
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/execute":
            self._send(404, {"error": "not found"})
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(n) or b"{}")
            units = float(req["compute_units"])
            t0 = time.perf_counter()
            checksum = compute_kernel(units)
            elapsed = time.perf_counter() - t0
            self._send(200, {
                "compute_units": units,
                "compute_elapsed_s": elapsed,
                "checksum": checksum,
            })
        except Exception as e:
            self._send(400, {"error": str(e)})

    def log_message(self, fmt, *args):
        return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8088)
    args = ap.parse_args()
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
