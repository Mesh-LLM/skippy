#!/usr/bin/env python3
"""Stand-in for `skippy serve` in the kit tests: answers /v1/models and streams chat completions over SSE.
Takes the serve arguments (only --bind-addr and --speculative-strategy are read). The mode comes from
FAKE_<STRATEGY>_MODE (FAKE_DFLASH_MODE, FAKE_DISABLED_MODE), default ok:
  ok           five content deltas, a usage frame, [DONE]
  short        two deltas and a short completion
  single_delta all requested tokens in one delta
  error_frame  one delta, then an error event and [DONE], as a backend failure is reported
  no_done      the deltas and usage, then the stream closes without [DONE]
  no_start     exits before listening"""
import http.server
import json
import os
import signal
import sys
import time

args = sys.argv[1:]
host, port = args[args.index("--bind-addr") + 1].rsplit(":", 1)
strategy = args[args.index("--speculative-strategy") + 1] if "--speculative-strategy" in args else "disabled"
mode = os.environ.get(f"FAKE_{strategy.upper()}_MODE", "ok")
if mode == "no_start":
    sys.exit(3)


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.end_headers()
        self.wfile.write(b'{"data":[{"id":"inkling-2-mini"}]}')

    def frame(self, obj):
        data = obj if isinstance(obj, str) else json.dumps(obj)
        self.wfile.write(f"data: {data}\n\n".encode())
        self.wfile.flush()

    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.end_headers()
        count = 2 if mode == "short" else request["max_tokens"]
        deltas = {"error_frame": 1, "single_delta": 1, "short": 2}.get(mode, 5)
        for i in range(deltas):
            self.frame({"choices": [{"delta": {"content": f"t{i} "}}]})
            time.sleep(0.01)
        if mode == "error_frame":
            self.frame({"error": {"message": "backend failed", "type": "server_error"}})
            self.frame("[DONE]")
            return
        self.frame({"choices": [], "usage": {"completion_tokens": count}, "timings": {"draft_n": 4, "draft_n_accepted": 3}})
        if mode != "no_done":
            self.frame("[DONE]")


signal.signal(signal.SIGINT, lambda *_: sys.exit(0))
http.server.HTTPServer((host, int(port)), Handler).serve_forever()
