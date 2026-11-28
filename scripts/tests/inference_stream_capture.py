"""Real local curl capture with synthetic SSE; no model or hardware qualification."""

import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

from lib import inference_stream_capture as capture


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        chunks = [{"choices": [{"delta": {"role": "assistant"}}]},
                  {"choices": [{"delta": {"content": "first"}}]},
                  {"choices": [{"delta": {"content": "last"}}]}]
        body = ("".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n").encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class StreamTests(unittest.TestCase):
    def test_coalesced_content_events_are_timestamped_and_role_events_excluded(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with patch.object(capture, "ENDPOINT", f"http://127.0.0.1:{server.server_port}"):
                result = capture.capture_stream({"fixture": True})
            self.assertEqual(len(result["content_event_ns"]), 2)
            self.assertEqual(result["content_event_ns"], sorted(result["content_event_ns"]))
            self.assertIn("data: [DONE]", result["raw_sse"])
            self.assertEqual(result["event_parse_errors"], [])
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
