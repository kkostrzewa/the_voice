#!/usr/bin/env python3
"""Turn a phrase into a layered "command voice" WAV.

usage: the_voice.py "Phrase." out.wav [--intensity 1] [--speed 1.05] [--gap 0.3]
       [--depth 1] [--whisper 1] [--grit 1.9] [--echo 1] [--models DIR]
needs: pip install kokoro-onnx soundfile scipy ; ffmpeg with rubberband
models: kokoro-v1.0.onnx and voices-v1.0.bin from
  https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0
"""
import argparse, os, re, subprocess, tempfile
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve, resample_poly
from kokoro_onnx import Kokoro

SR = 48000

def filt(x, f, kind, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)

def pitch(x, semitones, formant="shifted"):
    with tempfile.TemporaryDirectory() as d:
        a, b = d + "/a.wav", d + "/b.wav"
        sf.write(a, x, SR, subtype="FLOAT")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", a, "-af",
            f"rubberband=pitch={2**(semitones/12)}:formant={formant}:pitchq=quality",
            "-c:a", "pcm_f32le", b], check=True)
        return sf.read(b)[0]

def envelope(x, hz=18):
    return np.maximum(filt(np.abs(x), hz, "low"), 0)

def norm(x):
    return x / (np.sqrt(np.mean(x**2)) + 1e-9) * 0.1

def load(models="models"):
    return Kokoro(os.path.join(models, "kokoro-v1.0.onnx"),
                  os.path.join(models, "voices-v1.0.bin"))

def render(tts, phrase, intensity=1.0, speed=1.05, gap=0.3,
           depth=1.0, whisper=1.0, grit=1.9, echo=1.0):
    """Return stereo float audio at SR. The last four scale single layers."""
    k, rng = np.clip(intensity, 0, 1), np.random.default_rng(7)
    # A blended speaker, so it isn't any one stock voice.
    style = 0.6 * tts.get_voice_style("bf_emma") + 0.4 * tts.get_voice_style("af_kore")
    # Each sentence is spoken alone, with silence between for the swell to fill.
    parts = []
    for s in re.split(r"(?<=[.!?])\s+", phrase.strip()):
        if re.search(r"\w", s):
            y, r = tts.create(s.strip(), voice=style, speed=speed, lang="en-gb")
            parts += [resample_poly(y, SR, r), np.zeros(int(gap * SR))]
    if not parts:
        raise ValueError("Nothing to say: the phrase has no words.")
    x = np.concatenate(parts[:-1])
    pre, post = int(1.1 * SR), int(2.2 * SR)
    x = np.pad(x, (pre, post))
    n = len(x)
    fit = lambda y: np.pad(y[:n], (0, max(0, n - len(y))))
    delay = lambda y, ms: np.roll(y, int(ms * SR / 1000))

    lead = norm(filt(fit(pitch(x, -2, "preserved")), 80, "high"))
    low = norm(fit(pitch(x, -7)))
    deep = norm(np.tanh(4 * norm(fit(pitch(x, -12))) / 0.1) )
    deep = norm(filt(deep, 1800, "low"))
    # Whisper: noise shaped by the speech's own spectrum, slightly early.
    N, H = 1024, 256
    w = np.hanning(N); wh = np.zeros(n + N); nz = rng.standard_normal(n + N)
    for i in range(0, n - N, H):
        m = np.abs(np.fft.rfft(x[i:i+N] * w))
        m = np.convolve(m, np.ones(7) / 7, "same")
        ph = np.exp(1j * np.angle(np.fft.rfft(nz[i:i+N] * w)))
        wh[i:i+N] += np.fft.irfft(m * ph) * w
    wh = norm(filt(wh[:n], 900, "high"))
    t = np.arange(n) / SR
    env = envelope(x); env /= env.max()
    sub = np.sin(2 * np.pi * 43 * t) * filt(env, 5, "low") * 0.22

    def ir(sec, seed):
        g = np.random.default_rng(seed); m = int(sec * SR)
        return filt(g.standard_normal(m) * np.exp(-6.9 * np.arange(m) / m), [180, 4200], "band")
    dry_mid = lead + k * (0.75 * depth * low + 0.5 * grit * deep) + k * depth * sub
    chans = []
    for c in (0, 1):
        breath = delay(wh, -70 if c == 0 else -35) * 0.38 * k * whisper
        side = delay(low, 14 if c == 0 else 23) * 0.3 * k * depth
        src = lead + 0.6 * low
        tail = norm(fftconvolve(src, ir(2.0, 10 + c))[:n])
        # Reversed reverb: the word swells in before it is spoken.
        swell = norm(fftconvolve(src[::-1], ir(1.0, 20 + c))[:n][::-1])
        chans.append(dry_mid + breath + side + k * echo * (0.38 * tail + 0.45 * swell))
    y = np.stack(chans, 1)
    y = np.tanh(0.9 * y / np.percentile(np.abs(y), 99.5))
    y *= 0.89 / np.abs(y).max()
    f = int(0.4 * SR); y[-f:] *= np.linspace(1, 0, f)[:, None]
    return y

def main():
    p = argparse.ArgumentParser()
    p.add_argument("phrase"); p.add_argument("out")
    p.add_argument("--intensity", type=float, default=1.0, help="all effects, 0..1")
    p.add_argument("--speed", type=float, default=1.05)
    p.add_argument("--gap", type=float, default=0.3, help="seconds between sentences")
    for name in ("depth", "whisper", "grit", "echo"):
        p.add_argument("--" + name, type=float, default=1.9 if name == "grit" else 1.0, help="layer level, 0..2")
    p.add_argument("--models", default="models")
    a = vars(p.parse_args())
    out, tts = a.pop("out"), load(a.pop("models"))
    sf.write(out, render(tts, **a), SR, subtype="PCM_16")

if __name__ == "__main__":
    main()
