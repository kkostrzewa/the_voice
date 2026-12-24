// Speech and effects, off the page's main thread.
import { KokoroTTS } from "https://cdn.jsdelivr.net/npm/kokoro-js@1.2.1/dist/kokoro.web.js";
import { command, trim, wav } from "./dsp.js";

let ready;
async function load() {
  const res = await fetch("voice.bin");  // 0.6 bf_emma + 0.4 af_kore
  if (!res.ok) throw Error("Couldn't load the voice file.");
  const style = new Float32Array(await res.arrayBuffer());
  const tts = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", {
    dtype: "q8", device: "wasm",
    progress_callback: p => { if (p.status === "progress" && /\.onnx$/.test(p.file)) postMessage({status: `Downloading the speech model (first visit only): ${Math.round(p.progress)}%`}); },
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
    postMessage({status: "Loading the speech model…"});
    const tts = await (ready ??= load().catch(e => { ready = null; throw e; }));
    const parts = [];
    for (const [i, line] of lines.entries()) {
      postMessage({status: `Speaking ${i + 1} of ${lines.length}…`});
      parts.push(trim(await tts.generate(line, {voice: "bf_emma", speed}), 24000));  // "b" = British pronunciation
    }
    postMessage({status: "Layering…"});
    postMessage({blob: wav(command(parts, opts))});
  } catch (e) { postMessage({error: e.message || String(e)}); }
};
