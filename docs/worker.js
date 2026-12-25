// Speech and effects, off the page's main thread.
import { KokoroTTS, env } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js";
import { command, trim, wav } from "./dsp.js";

// Download sizes in bytes, used until the server reports its own.
const ENGINE = 21.6e6, MODEL = 92.4e6;

// The library fetches its WebAssembly engine without reporting progress, so fetch it here and hand it over.
async function engine(progress) {
  const file = env.wasmPaths + "ort-wasm-simd-threaded.jsep";
  const res = await fetch(file + ".wasm");
  if (!res.ok) throw Error("Couldn't load the speech engine.");
  const chunks = [], reader = res.body.getReader();
  for (let done = 0, c; !(c = await reader.read()).done;) { chunks.push(c.value); progress(done += c.value.length); }
  env.wasmPaths = {mjs: file + ".mjs", wasm: URL.createObjectURL(new Blob(chunks, {type: "application/wasm"}))};
}

let ready;
async function load() {
  const res = await fetch("voice.bin");  // 0.6 bf_emma + 0.4 af_kore
  if (!res.ok) throw Error("Couldn't load the voice file.");
  const style = new Float32Array(await res.arrayBuffer());
  if (typeof env.wasmPaths === "string") await engine(done => postMessage({step: "download", done, total: ENGINE + MODEL}));
  const tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
    dtype: "q8", device: "wasm",
    progress_callback: p => { if (p.status === "progress" && /\.onnx$/.test(p.file)) postMessage({step: "download", done: ENGINE + p.loaded, total: ENGINE + p.total}); },
  });
  // The library only knows its stock voices, so feed it our blend directly.
  tts.generate_from_ids = async (ids, {speed}) => {
    const at = 256 * Math.min(Math.max(ids.dims.at(-1) - 2, 0), 509), T = ids.constructor;
    const {waveform} = await tts.model({input_ids: ids, style: new T("float32", style.slice(at, at + 256), [1, 256]), speed: new T("float32", [speed], [1])});
    return waveform.data;
  };
  return tts;
}

onmessage = async ({data: {phrase, speed, ...opts}}) => {
  try {
    const lines = phrase.split(/(?<=[.!?])\s+/).filter(s => /[\p{L}\p{N}]/u.test(s));
    if (!lines.length) throw Error("Nothing to say: the phrase has no words.");
    postMessage({step: "load", lines: lines.map(l => l.length)});
    const tts = await (ready ??= load().catch(e => { ready = null; throw e; }));
    const parts = [];
    for (const [i, line] of lines.entries()) {
      postMessage({step: "speak", i});
      parts.push(trim(await tts.generate(line, {voice: "bf_emma", speed}), 24000));  // "b" = British pronunciation
    }
    postMessage({step: "layer"});
    postMessage({blob: wav(command(parts, opts))});
  } catch (e) { postMessage({error: e.message || String(e)}); }
};
