"""Exercise the HTTP benchmark's handling of provider errors in SSE."""

import json
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "bench_server.py"


class StreamingBenchmarkErrorTests(unittest.TestCase):
    def test_failed_streams_are_excluded_from_the_report(self):
        error = {
            "error": {
                "message": "generation could not finish",
                "type": "server_error",
                "code": "generation_failed",
            }
        }
        partial = {"choices": [{"delta": {"content": "partial"}}]}
        complete = {"choices": [{"delta": {"content": "complete"}, "finish_reason": "stop"}]}
        streams = iter([(partial, error), (error,), (complete,)])

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                body = "".join(f"data: {json.dumps(event)}\n\n" for event in next(streams))
                self.wfile.write((body + "data: [DONE]\n\n").encode())

        with HTTPServer(("127.0.0.1", 0), Handler) as server, tempfile.TemporaryDirectory() as tmp:
            listener = threading.Thread(target=server.serve_forever, daemon=True)
            listener.start()
            report = Path(tmp) / "report.json"
            try:
                result = subprocess.run(
                    [sys.executable, str(SCRIPT), "--url", f"http://127.0.0.1:{server.server_port}",
                     "--workload", "he", "--n-sample", "3", "--out", str(report)],
                    check=True, capture_output=True, text=True, timeout=10,
                )
                reported = json.loads(report.read_text())["he"]
            finally:
                server.shutdown()
                listener.join()

        self.assertEqual([row["text"] for row in reported], ["complete"])
        self.assertEqual(result.stdout.count("FAILED: generation could not finish"), 2)
        self.assertIn("[he] 1 prompts", result.stdout)


if __name__ == "__main__":
    unittest.main()
