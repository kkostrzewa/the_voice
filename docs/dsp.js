// Browser port of the effects in the_voice.py. Keep the two in step.
export const SR = 48000;

const zeros = n => new Float32Array(n);
const map = (x, f) => { const y = zeros(x.length); for (let i = 0; i < y.length; i++) y[i] = f(x[i], i); return y; };
const peak = x => { let m = 0; for (const v of x) m = Math.max(m, Math.abs(v)); return m; };
const norm = x => { let s = 0; for (const v of x) s += v * v; const g = 0.1 / (Math.sqrt(s / x.length) + 1e-9); return map(x, v => v * g); };
const delay = (x, ms) => { const d = Math.trunc(ms * SR / 1000); return map(x, (_, i) => x[i - d] || 0); };
const hann = n => Float32Array.from({length: n}, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / n));

function random(seed) {  // normal deviates, repeatable
  const u = () => { seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

function filt(x, hz, kind) {  // 2nd-order Butterworth
  const w = 2 * Math.PI * hz / SR, c = Math.cos(w), al = Math.sin(w) / Math.SQRT2, a0 = 1 + al;
  const s = kind === "low" ? 1 : -1, b0 = (1 - s * c) / 2 / a0, b1 = s * 2 * b0, a1 = -2 * c / a0, a2 = (1 - al) / a0;
  let x1 = 0, x2 = 0, y1 = 0, y2 = 0;
  return map(x, v => { const y = b0 * (v + x2) + b1 * x1 - a1 * y1 - a2 * y2; x2 = x1; x1 = v; y2 = y1; y1 = y; return y; });
}

const tables = new Map();
function fft(re, im) {  // in place; length must be a power of two
  const n = re.length;
  if (!tables.has(n)) tables.set(n, [Float64Array.from({length: n / 2}, (_, i) => Math.cos(2 * Math.PI * i / n)),
                                     Float64Array.from({length: n / 2}, (_, i) => -Math.sin(2 * Math.PI * i / n))]);
  const [C, S] = tables.get(n);
  for (let i = 1, j = 0; i < n; i++) {
    let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b;
    if (i < j) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
  }
  for (let h = 1; h < n; h *= 2) for (let k = 0, st = n / h / 2; k < h; k++) {
    const c = C[k * st], s = S[k * st];
    for (let i = k; i < n; i += 2 * h) {
      const j = i + h, r = re[j] * c - im[j] * s, m = re[j] * s + im[j] * c;
      re[j] = re[i] - r; im[j] = im[i] - m; re[i] += r; im[i] += m;
    }
  }
}
const ifft = (re, im) => { fft(im, re); const n = re.length; for (let i = 0; i < n; i++) { re[i] /= n; im[i] /= n; } };

function convolve(x, h) {  // first x.length samples
  let n = 1; while (n < x.length + h.length) n *= 2;
  const ar = new Float64Array(n), ai = new Float64Array(n), br = new Float64Array(n), bi = new Float64Array(n);
  ar.set(x); br.set(h); fft(ar, ai); fft(br, bi);
  for (let i = 0; i < n; i++) { const r = ar[i] * br[i] - ai[i] * bi[i]; ai[i] = ar[i] * bi[i] + ai[i] * br[i]; ar[i] = r; }
  ifft(ar, ai);
  return Float32Array.from(ar.subarray(0, x.length));
}

const HALF = 16, FINE = 512;  // windowed-sinc table, for steps <= 1
const SINC = Float32Array.from({length: HALF * FINE + 2}, (_, i) => {
  const t = i / FINE; return t >= HALF ? 0 : (t ? Math.sin(Math.PI * t) / (Math.PI * t) : 1) * (0.5 + 0.5 * Math.cos(Math.PI * t / HALF)); });
export function resample(x, step, n) {
  const y = zeros(n);
  for (let i = 0; i < n; i++) {
    const p = i * step, k = Math.floor(p); let s = 0;
    for (let j = Math.max(0, k - HALF + 1), e = Math.min(x.length - 1, k + HALF); j <= e; j++) {
      const t = Math.abs(p - j) * FINE, q = t | 0; s += x[j] * (SINC[q] + (t - q) * (SINC[q + 1] - SINC[q]));
    }
    y[i] = s;
  }
  return y;
}

function squeeze(x, ratio) {  // WSOLA: shorten to ratio * length, pitch unchanged
  const N = 1920, H = N / 2, R = 480, w = hann(N), n = Math.ceil(x.length * ratio), y = zeros(n + N);
  let prev = 0;
  for (let o = 0; o < n; o += H) {
    const want = Math.round(o / ratio); let best = want;
    if (o) {
      let top = -Infinity; const ref = prev + H;
      for (let d = -R; d <= R; d += 2) {
        let c = 0, e = 1e-9; const p = want + d;
        for (let i = 0; i < H; i += 4) { const v = x[p + i] || 0; c += v * (x[ref + i] || 0); e += v * v; }
        c /= Math.sqrt(e); if (c > top) { top = c; best = p; }
      }
    }
    for (let i = 0; i < N; i++) y[o + i] += w[i] * (x[best + i] || 0);
    prev = best;
  }
  return y.subarray(0, n);
}
const pitch = (x, semitones) => { const r = 2 ** (semitones / 12); return resample(squeeze(x, r), r, x.length); };

function frames(n, x, z, edit) {  // overlap-add two signals through a spectral edit
  const N = 1024, H = 256, w = hann(N), y = zeros(n + N);
  const ar = new Float64Array(N), ai = new Float64Array(N), br = new Float64Array(N), bi = new Float64Array(N);
  for (let i = 0; i + N < n; i += H) {
    for (let j = 0; j < N; j++) { ar[j] = x[i + j] * w[j]; br[j] = z[i + j] * w[j]; ai[j] = bi[j] = 0; }
    fft(ar, ai); fft(br, bi); edit(ar, ai, br, bi, N); ifft(br, bi);
    for (let j = 0; j < N; j++) y[i + j] += br[j] * w[j] / 1.5;
  }
  return y.subarray(0, n);
}
function smooth(re, im, r) {  // spectral magnitude averaged over 2r+1 bins
  const n = re.length, m = new Float64Array(n), out = new Float64Array(n);
  for (let i = 0; i < n; i++) m[i] = Math.hypot(re[i], im[i]);
  let s = 0; for (let i = -r; i <= r; i++) s += m[i + n & n - 1];
  for (let i = 0; i < n; i++) { out[i] = s / (2 * r + 1); s += m[i + r + 1 & n - 1] - m[i - r + n & n - 1]; }
  return out;
}
// Give the shifted voice back the original's formants.
const keepFormants = (x, shifted) => frames(x.length, x, shifted, (ar, ai, br, bi, N) => {
  const a = smooth(ar, ai, 5), b = smooth(br, bi, 5);
  for (let i = 0; i < N; i++) { const g = Math.min(4, a[i] / (b[i] + 1e-6)); br[i] *= g; bi[i] *= g; }
});
const whispered = (x, rnd) => frames(x.length, x, map(x, rnd), (ar, ai, br, bi, N) => {
  const a = smooth(ar, ai, 3);
  for (let i = 0; i < N; i++) { const g = a[i] / (Math.hypot(br[i], bi[i]) + 1e-9); br[i] *= g; bi[i] *= g; }
});

export function trim(x, rate) {  // drop near-silence at both ends
  const hop = Math.round(rate / 50), rms = [];
  for (let i = 0; i < x.length; i += hop) { let s = 0, e = Math.min(x.length, i + hop); for (let j = i; j < e; j++) s += x[j] * x[j]; rms.push(Math.sqrt(s / (e - i))); }
  const floor = Math.max(...rms) / 1000, loud = v => v > floor, a = rms.findIndex(loud), b = rms.findLastIndex(loud);
  return a < 0 ? x : x.slice(Math.max(0, a - 1) * hop, (b + 2) * hop);
}

/** parts: one mono 24 kHz Float32Array per sentence. Returns [left, right] at SR. */
export function command(parts, {intensity: k = 0.8, gap = 0.55, depth = 1, whisper = 1, grit = 1, echo = 1} = {}) {
  const pre = Math.trunc(1.1 * SR), post = Math.trunc(2.2 * SR), g = Math.trunc(gap * SR);
  const up = parts.map(p => resample(p, 0.5, p.length * 2));
  const n = pre + post + g * (up.length - 1) + up.reduce((s, u) => s + u.length, 0), x = zeros(n);
  let at = pre; for (const u of up) { x.set(u, at); at += u.length + g; }

  const lead = norm(filt(keepFormants(x, pitch(x, -2)), 80, "high"));
  const low = norm(pitch(x, -7));
  const deep = norm(filt(norm(map(norm(pitch(x, -12)), v => Math.tanh(40 * v))), 1800, "low"));
  const wh = norm(filt(whispered(x, random(7)), 900, "high"));
  let env = map(filt(map(x, Math.abs), 18, "low"), v => Math.max(v, 0));
  const top = peak(env) || 1; env = filt(map(env, v => v / top), 5, "low");

  const ir = (sec, seed) => { const rnd = random(seed), m = Math.trunc(sec * SR), h = zeros(m);
    for (let i = 0; i < m; i++) h[i] = rnd() * Math.exp(-6.9 * i / m); return filt(filt(h, 180, "high"), 4200, "low"); };
  const src = map(lead, (v, i) => v + 0.6 * low[i]), rev = src.slice().reverse();
  const out = [0, 1].map(c => {
    const breath = delay(wh, c ? -35 : -70), side = delay(low, c ? 23 : 14);
    const tail = norm(convolve(src, ir(2, 10 + c))), swell = norm(convolve(rev, ir(1, 20 + c)).reverse());
    return map(lead, (v, i) => v + k * (0.75 * depth * low[i] + 0.5 * grit * deep[i]
      + depth * 0.22 * env[i] * Math.sin(2 * Math.PI * 43 * i / SR) + 0.38 * whisper * breath[i]
      + 0.3 * depth * side[i] + echo * (0.38 * tail[i] + 0.45 * swell[i])));
  });
  const mags = Float32Array.from([...out[0], ...out[1]], Math.abs).sort(), ref = mags[Math.floor(0.995 * mags.length)] || 1;
  const hot = out.map(y => map(y, v => Math.tanh(0.9 * v / ref))), gain = 0.89 / (Math.max(...hot.map(peak)) || 1), f = 0.4 * SR;
  return hot.map(y => map(y, (v, i) => v * gain * Math.min(1, (n - 1 - i) / f)));
}

export function wav([l, r]) {
  const n = l.length, d = new DataView(new ArrayBuffer(44 + 4 * n)), str = (o, s) => [...s].forEach((c, i) => d.setUint8(o + i, c.charCodeAt(0)));
  str(0, "RIFF"); d.setUint32(4, 36 + 4 * n, true); str(8, "WAVEfmt "); d.setUint32(16, 16, true); d.setUint16(20, 1, true); d.setUint16(22, 2, true);
  d.setUint32(24, SR, true); d.setUint32(28, SR * 4, true); d.setUint16(32, 4, true); d.setUint16(34, 16, true); str(36, "data"); d.setUint32(40, 4 * n, true);
  for (let i = 0; i < n; i++) { d.setInt16(44 + 4 * i, l[i] * 32767, true); d.setInt16(46 + 4 * i, r[i] * 32767, true); }
  return new Blob([d], {type: "audio/wav"});
}
