"""測試用：模擬 llama-server 的 /health 與 chat 介面。"""

import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer


class Handler(BaseHTTPRequestHandler):
    def _reply(self, data):
        body = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply({"status": "ok"})

    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        last_line = payload["messages"][-1]["content"].splitlines()[-1]
        self._reply({"choices": [{"message": {"content": f" 譯:{last_line} "}}]})

    def log_message(self, *_):
        pass


if "broken" in sys.argv[sys.argv.index("-m") + 1]:
    sys.exit("model load failed")
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), Handler).serve_forever()
