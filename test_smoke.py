"""Needs the model files and ffmpeg.  usage: python3 -m unittest"""
import json
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
