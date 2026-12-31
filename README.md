# MOSS Studio

Turn a story or a dialog into speech on your own Mac. MOSS Studio is a web page, JSON API, menu-bar app and MCP server around
[MOSS-TTS v1.5](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-v1.5). It listens to every line it records and tries again when
the words come out wrong.

**You need** an Apple Silicon Mac with about 32 GB of memory (rendering peaks near 14 GB) and macOS 14 or later, plus
[uv](https://docs.astral.sh/uv/) and ffmpeg. The menu-bar app also needs Xcode's command line tools. Setting up downloads about
24 GB of models and converts one of them, so have about 35 GB of disk space free.

This is a personal project, shared as it is.

## What it does

- **Voices** are clips: each WAV in `~/Library/Application Support/moss-studio/voices` is a voice, named after its file.
  One person speaking, 3 to 60 seconds. Only use a real person's voice with their permission. `voices/` in this repo holds
  the two it starts with, both synthetic (`narrator`, the default, and `narrator-2`), copied there on the first start.
- **Story:** plain paragraphs, split into short chunks. **Dialog:** one `Name: text` per line, a voice for each name.
- **Pauses:** `<p:500>` is half a second. **No tones:** tags like `[serious]` are refused, because they would be read aloud.
- **Checks:** every take is transcribed with Whisper and compared with the script. A take with wrong or extra words, a stray
  sound, or far too long is retried, up to four takes; if none is right, the closest is kept with a warning.
- **Check words first:** says a script's uncommon words one by one before a long render and lists the doubtful ones.
- **Fixing:** retake or edit one line, change the pause after it, or save a respelling for a word the voice gets wrong.
- **Files:** one MP3 or WAV, and SRT captions.

English only. The Whisper model (about 0.5 GB) downloads the first time it is needed; after that everything works offline.

## Set up

```bash
git clone https://github.com/kevinroberts/MOSS-studio.git ~/moss-studio && cd ~/moss-studio
uv venv --python 3.12 .venv && uv pip install -r requirements.txt

# the model, converted to 8 bits
.venv/bin/hf download OpenMOSS-Team/MOSS-TTS-v1.5 --local-dir models/MOSS-TTS-v1.5
.venv/bin/python -m mlx_audio.convert --hf-path models/MOSS-TTS-v1.5 --mlx-path models/MOSS-TTS-v1.5-8bit -q --q-bits 8
# its audio decoder, in the converted model's folder
.venv/bin/hf download OpenMOSS-Team/MOSS-Audio-Tokenizer --local-dir models/MOSS-TTS-v1.5-8bit/audio_tokenizer

.venv/bin/python studio.py          # then open http://127.0.0.1:7862
```

`models/MOSS-TTS-v1.5` (17 GB) can be deleted once the converted model works.

**Start at login, with a menu-bar app (optional)**

```bash
AGENT=~/Library/LaunchAgents/io.github.kevinroberts.moss-studio.plist
sed "s#__REPO__#$PWD#g; s#__HOME__#$HOME#g" deploy/moss-studio.plist > "$AGENT"
launchctl bootstrap gui/$(id -u) "$AGENT"
menubar/build.sh          # builds /Applications/MOSS Studio.app
```

The app's binary has a CLI: `--status`, `--start`, `--stop` (stays off until started), `--restart`, `--open-at-login`.

**Use it from Claude (optional)**

```bash
claude mcp add moss-studio -s user -- "$(which uv)" run --script "$PWD/mcp-server/moss_studio_mcp.py"
```

Log: `~/Library/Logs/moss-studio.log` when it starts at login. Jobs: `~/Library/Caches/moss-studio`, kept 24 hours, gone after a
restart. The pronunciation list and the words that passed a check are beside the voices folder. The model leaves memory after
10 idle minutes.

## Layout

| Path | What |
| --- | --- |
| `studio.py` | HTTP server (127.0.0.1:7862) and the page |
| `moss_engine.py` | The model: voice clip, pauses, length cap, loudness (-16 LUFS), 24 kHz |
| `studio_jobs.py` | Queue, one model thread, retries, retakes and edits, episode join, MP3 (160 kbps, the most at 24 kHz) |
| `studio_voices.py` | The voices folder |
| `studio_script.py` | Splitting a script into lines |
| `studio_words.py`, `studio_sounds.py`, `studio_listener.py`, `studio_whisper.py` | The checks after each take |
| `studio_checks.py`, `studio_common_words.txt` | The word check before a render |
| `studio_pronunciations.py`, `studio_captions.py` | Saved respellings; SRT captions |
| `studio_turns.py` | Waiting for another app that needs the memory (see below) |
| `mcp-server/`, `menubar/`, `deploy/` | MCP server for Claude, menu-bar app, LaunchAgent |
| `models/` (not in git) | `MOSS-TTS-v1.5-8bit`, with the audio decoder in its `audio_tokenizer` folder |

MOSS Studio grew out of Caramel Studio, a similar app of mine for another model, which isn't public. The two don't fit in memory
together, so before each line this one asks `http://127.0.0.1:7861/api/status` whether Caramel Studio has work, and waits if it
does. Without that app it just carries on.

## Tests

None of them need the model.

```bash
.venv/bin/python -m unittest discover -s tests -t . -p "test_[!s]*.py"     # the engine, with a fake model
.venv/bin/python -m unittest $(ls tests/test_studio_*.py | grep -v mcp | sed 's/\.py//; s#/#.#')
uv run --no-project --with "mcp>=2.4,<3" python -m unittest tests.test_studio_mcp
```

## API

The page's **API** section has examples. `POST /api/jobs {script, mode?, voices?, voice?, gap_ms?}`, `GET /api/jobs[/{id}]`,
`DELETE /api/jobs/{id}`, `POST /api/jobs/{id}/lines/{n}/retake|edit|gap`, `GET /api/jobs/{id}/episode.wav|mp3|srt`,
`POST /api/parse`, `GET /api/voices`, `GET /api/status`, `/api/pronunciations`, `/api/checks`. Only the Mac it runs on can
connect, and POSTs must be JSON.

## License

Apache License 2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE) for credits.
