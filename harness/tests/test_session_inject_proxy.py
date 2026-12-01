"""Loopback coverage for the Claude session proxy's SSE relay."""

from __future__ import annotations

import http.client
import importlib.util
import json
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "clients" / "session_inject_proxy.py"
SPEC = importlib.util.spec_from_file_location("session_inject_proxy", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
proxy_module = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(proxy_module)


class SessionInjectProxyTests(unittest.TestCase):
    def test_forwards_short_sse_events_before_the_upstream_finishes(self) -> None:
        finish = threading.Event()
        requests = []
        first = b"event: message_start\ndata: {}\n\n"
        last = b"event: message_stop\ndata: {}\n\n"

        class UpstreamHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def write_event(self, event: bytes) -> None:
                self.wfile.write(event)
                self.wfile.flush()

            def do_POST(self) -> None:
                requests.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                self.write_event(first)
                if finish.wait(timeout=5):
                    self.write_event(last)
                self.close_connection = True

        class ProxyHandler(proxy_module.Handler):
            session_id = "conversation-test"

        address = ("127.0.0.1", 0)
        with (
            ThreadingHTTPServer(address, UpstreamHandler) as upstream,
            ThreadingHTTPServer(address, ProxyHandler) as proxy,
        ):
            ProxyHandler.upstream = f"http://127.0.0.1:{upstream.server_port}"
            for server in (upstream, proxy):
                threading.Thread(target=server.serve_forever, daemon=True).start()
            connection = http.client.HTTPConnection("127.0.0.1", proxy.server_port, timeout=5)
            try:
                connection.request("POST", "/v1/messages", b"{}")
                with connection.getresponse() as response, ThreadPoolExecutor(max_workers=1) as executor:
                    try:
                        self.assertEqual(response.status, 200)
                        self.assertEqual(
                            executor.submit(response.readline).result(timeout=2),
                            b"event: message_start\n",
                        )
                    finally:
                        finish.set()
                    self.assertEqual(response.read(), first.partition(b"\n")[2] + last)
                self.assertEqual(requests, [{"extra_body": {"session_id": "conversation-test"}}])
            finally:
                finish.set()
                connection.close()
                proxy.shutdown()
                upstream.shutdown()


if __name__ == "__main__":
    unittest.main()
