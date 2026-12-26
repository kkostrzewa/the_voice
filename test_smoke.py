"""Needs the model files and ffmpeg.  usage: python3 -m unittest"""
import json
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

import numpy as np

import app
import the_voice


class Render(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tts = the_voice.load(Path(__file__).with_name("models"))

    def test_audible_and_not_clipped(self):
        y = the_voice.render(self.tts, "Come here. Sit.")
        self.assertEqual(y.shape[1], 2)
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(np.sqrt(np.mean(y**2)), 0.02)
        self.assertLess(np.abs(y).max(), 0.95)

    def test_no_words(self):
        with self.assertRaises(ValueError):
            the_voice.render(self.tts, "...")


class Parse(unittest.TestCase):
    def test_good(self):
        self.assertEqual(app.parse('{"phrase": " Go. ", "speed": 0.9}'),
                         ("Go.", {"speed": 0.9}))

    def test_bad(self):
        for body in ("junk", "[]", '{"phrase": ""}', '{"phrase": "a", "speed": 9}',
                     '{"phrase": "a", "echo": NaN}', json.dumps({"phrase": "a" * 301})):
            with self.subTest(body[:40]), self.assertRaises(ValueError):
                app.parse(body)


class Page(unittest.TestCase):
    def test_served_with_a_query(self):
        with ThreadingHTTPServer(("127.0.0.1", 0), app.Handler) as server:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                for path in ("/", "/?phrase=Sit."):
                    with self.subTest(path), urlopen(f"http://127.0.0.1:{server.server_port}{path}") as r:
                        self.assertIn(b'data-backend="server"', r.read())
                with urlopen(f"http://127.0.0.1:{server.server_port}/opening.jpg") as r:
                    self.assertEqual(r.headers["Content-Type"], "image/jpeg")
                    self.assertTrue(r.read().startswith(b"\xff\xd8"))
            finally:
                server.shutdown()


if __name__ == "__main__":
    unittest.main()
