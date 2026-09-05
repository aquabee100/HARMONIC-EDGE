from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

from harmonic_testbed.edge_worker import (
    compute_kernel,
    benchmark,
)




COMPUTE_LOCK = threading.Lock()


class Handler(BaseHTTPRequestHandler):
    server_version = "HarmonicEdgeReplayWorker/1.0"

    def _send(self, status, payload):
        raw = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header(
            "Content-Type",
            "application/json",
        )
        self.send_header(
            "Content-Length",
            str(len(raw)),
        )
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        if self.path.startswith("/health"):
            self._send(
                200,
                {"ok": True},
            )
            return

        if self.path.startswith("/benchmark"):
            t0 = time.perf_counter()
            speed = benchmark(1.0)

            self._send(
                200,
                {
                    "compute_units_per_s":
                        speed,
                    "benchmark_wall_s":
                        time.perf_counter() - t0,
                },
            )
            return

        self._send(
            404,
            {"error": "not found"},
        )

    def do_POST(self):
        if self.path != "/execute":
            self._send(
                404,
                {"error": "not found"},
            )
            return

        try:
            request_received = (
                time.perf_counter()
            )

            n = int(
                self.headers.get(
                    "Content-Length",
                    "0",
                )
            )

            req = json.loads(
                self.rfile.read(n)
                or b"{}"
            )

            units = float(
                req["compute_units"]
            )

            task_id = req.get(
                "task_id"
            )


            queue_enter = (
                time.perf_counter()
            )

            with COMPUTE_LOCK:
                compute_start = (
                    time.perf_counter()
                )

                queue_wait = (
                    compute_start
                    - queue_enter
                )

                checksum = (
                    compute_kernel(units)
                )

                compute_end = (
                    time.perf_counter()
                )

            self._send(
                200,
                {
                    "task_id":
                        task_id,

                    "compute_units":
                        units,

                    "queue_wait_s":
                        queue_wait,

                    "compute_elapsed_s":
                        (
                            compute_end
                            - compute_start
                        ),

                    "worker_elapsed_s":
                        (
                            compute_end
                            - request_received
                        ),

                    "checksum":
                        checksum,
                },
            )

        except Exception as e:
            self._send(
                400,
                {"error": str(e)},
            )

    def log_message(
        self,
        fmt,
        *args,
    ):
        return


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--host",
        default="0.0.0.0",
    )

    ap.add_argument(
        "--port",
        type=int,
        default=8088,
    )

    args = ap.parse_args()

    ThreadingHTTPServer(
        (args.host, args.port),
        Handler,
    ).serve_forever()


if __name__ == "__main__":
    main()
