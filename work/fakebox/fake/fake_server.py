import os, sys, http.server, socketserver
port = int(sys.argv[sys.argv.index("--port") + 1]); m = os.environ.get("PARC_OFT_MODEL", "")
assert os.path.isfile(os.path.join(m, "config.json")), f"model missing {m}"
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.end_headers(); self.wfile.write(m.encode())
    def log_message(self, *x): pass
socketserver.TCPServer.allow_reuse_address = True
with socketserver.TCPServer(("127.0.0.1", port), H) as s: s.serve_forever()
