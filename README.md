# the_voice

Turns a phrase into a layered "command voice", in the spirit of the Bene Gesserit in *Dune*. It runs on your own machine or entirely in a browser, and doesn't need a GPU.

[Demo clip](demo.mp3): "Put down the phone. Look at me. Now, tell the truth."

![The web page, with a phrase box, sliders and a rendered take](screenshot.png)

## Hosted version

https://kkostrzewa.github.io/the_voice/

There is no server: the speech model runs in the browser through WebAssembly, and `docs/dsp.js` is a JavaScript port of the effects in `the_voice.py`. The first render downloads about 115 MB from Hugging Face and jsDelivr. Phrases you type are not uploaded. [GoatCounter](https://www.goatcounter.com) counts page views, renders and downloads on that address only, so forks and local use are not counted.

To share a phrase, use "Copy link" under a take, or put the phrase in the address yourself, up to 300 characters:

https://kkostrzewa.github.io/the_voice/?phrase=Come+here.+Sit%2E

The link fills the phrase box in place of the default, but doesn't carry the slider settings. Unlike a typed phrase, one in a link reaches GitHub, which hosts the page, as part of the address. The page then moves it after a `#` in the address bar, which GoatCounter doesn't receive. A link with `#phrase=` instead of `?phrase=` works too, and keeps the phrase from GitHub.

While a phrase renders, a progress bar shows the time left. The download part is measured. The speech and effects parts are estimates, based on timings from earlier renders that the browser keeps in local storage. They are rough the first time on a new device.

Before the first render, a check of about 0.1 seconds makes sure the browser can run the engine and measures how fast the device is. Slow or low-memory devices get a warning, and browsers that can't run it are told so before the download.

Each take downloads as an MP4, named after the phrase, that opens on a veiled figure and dissolves into the phrase as the voice comes in. The browser does the encoding with [Mediabunny](https://mediabunny.dev), loaded from jsDelivr. If that fails, you get a WAV instead.

It uses a smaller, quantized copy of the model and its own pitch shifter, so it sounds close to the Python version but not identical. If you change an effect, change it in both files.

To publish a fork: Settings > Pages > Deploy from a branch > `main`, `/docs`.

## Local setup

You need Python 3.10 to 3.13 and an ffmpeg built with rubberband. This should print a line:

```sh
ffmpeg -filters | grep rubberband
```

Then:

```sh
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
./fetch_models.sh    # about 350 MB, into models/
```

The pinned versions were tested on Python 3.13. If pip can't resolve them on an older Python, remove the version numbers.

## Use

The same web page, at http://localhost:8000, with Python rendering the voice (making the MP4 still needs internet access, to load Mediabunny):

```sh
python3 app.py
```

It listens on localhost only and has no login, so don't expose it to a network as is.

Command line:

```sh
python3 the_voice.py "Come here. Sit." out.wav --whisper 1.5
```

| Option | Default | Effect |
|---|---|---|
| `--intensity` | 1 | All effects together, 0 to 1 |
| `--speed` | 1.05 | Speaking rate |
| `--gap` | 0.3 | Seconds of silence between sentences |
| `--depth` | 1 | Low pitch layer and sub-bass, 0 to 2 |
| `--whisper` | 1 | Whispered double, 0 to 2 |
| `--grit` | 1.9 | Distorted octave-down layer, 0 to 2 |
| `--echo` | 1 | Reverb, forward and reversed, 0 to 2 |

Short imperatives work best.

## How it works

[Kokoro](https://github.com/thewh1teagle/kokoro-onnx) speaks each sentence in a blend of two of its stock voices. These layers are then mixed:

- **Lead:** the voice, 2 semitones down
- **Low:** 7 semitones down, spread slightly in stereo
- **Grit:** 12 semitones down, distorted
- **Whisper:** noise shaped by the speech's own spectrum, 35 to 70 ms early
- **Sub-bass:** a 43 Hz tone that follows the loudness of the speech
- **Reversed reverb:** makes each sentence swell in before it is spoken

## Test

```sh
python3 -m unittest
```

## License

MIT for the code here. The dependencies and model files have their own licenses.

The opening image, `docs/opening.jpg`, is cropped from [*The White Nun*](https://www.metmuseum.org/art/collection/search/285650) by Pierre-Louis Pierson, 1856–57, a photograph of the Countess of Castiglione. It is in the public domain, from The Met's Open Access collection.
