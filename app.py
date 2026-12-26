#!/usr/bin/env python3
"""Local web page for the_voice.py.  usage: app.py [--port 8000] [--models DIR]"""
import argparse, io, json, math, threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import soundfile as sf
import the_voice

PAGE = Path(__file__).with_name("docs") / "index.html"
MAX_CHARS = 300
LIMITS = {"intensity": (0, 1), "speed": (0.5, 1.3), "gap": (0, 2),
          "depth": (0, 2), "whisper": (0, 2), "grit": (0, 2), "echo": (0, 2)}
busy = threading.Lock()  # one render at a time

def parse(body):
    d = json.loads(body)
    if not isinstance(d, dict) or not isinstance(d.get("phrase"), str):
        raise ValueError("Send a phrase.")
    phrase = d["phrase"].strip()
    if not phrase or len(phrase) > MAX_CHARS:
        raise ValueError(f"The phrase must be 1 to {MAX_CHARS} characters.")
    opts = {}
    for name, (lo, hi) in LIMITS.items():
        if name in d:
            v = d[name]
            if type(v) not in (int, float) or not math.isfinite(v) or not lo <= v <= hi:
                raise ValueError(f"{name} must be between {lo} and {hi}.")
            opts[name] = v
    return phrase, opts

class Handler(BaseHTTPRequestHandler):
    def send(self, code, kind, data):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path.partition("?")[0] == "/":  # the page itself reads ?phrase=
            self.send(200, "text/html; charset=utf-8", PAGE.read_bytes().replace(
                b'data-backend="browser"', b'data-backend="server"'))
        elif self.path == "/opening.jpg":  # the first image in the MP4
            self.send(200, "image/jpeg", PAGE.with_name("opening.jpg").read_bytes())
        else:
            self.send(404, "text/plain", b"Not found")

    def do_POST(self):
        if self.path != "/render":
            return self.send(404, "text/plain", b"Not found")
        # Requiring JSON stops other sites' pages from posting here.
        if self.headers.get_content_type() != "application/json":
            return self.send(415, "text/plain", b"Send JSON")
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 10_000:
                raise ValueError("Request is empty or too large.")
            phrase, opts = parse(self.rfile.read(size))
            with busy:
                y = the_voice.render(self.server.tts, phrase, **opts)
        except ValueError as e:
            return self.send(400, "text/plain; charset=utf-8", str(e).encode())
        except Exception as e:
            self.log_error("render failed: %r", e)
            return self.send(500, "text/plain", b"Render failed. See the terminal.")
        buf = io.BytesIO()
        sf.write(buf, y, the_voice.SR, format="WAV", subtype="PCM_16")
        self.send(200, "audio/wav", buf.getvalue())

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--models", default="models")
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.tts = the_voice.load(a.models)
    print(f"http://localhost:{a.port}  (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
