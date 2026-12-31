"""MOSS Studio: turn pasted dialog or narration into one episode, spoken by MOSS-TTS v1.5 on this Mac.

Run:  .venv/bin/python studio.py            (http://127.0.0.1:7862, this Mac only)
"""

import argparse
import json
import re
import shutil
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qs, unquote, urlsplit

from studio_checks import CheckBusy
from studio_jobs import QueueFull, Studio
from studio_listener import Listener
from studio_pronunciations import Pronunciations
from studio_script import ScriptError
from studio_turns import caramel_busy
from studio_voices import Voices

PORT = 7862
HERE = Path(__file__).resolve().parent
MODEL = HERE / "models/MOSS-TTS-v1.5-8bit"
MAX_REQUEST_BYTES = 1_000_000
CACHE_ROOT = Path.home() / "Library/Caches/moss-studio"
SUPPORT = Path.home() / "Library/Application Support/moss-studio"

JOB_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})$")
LINE_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/lines/(\d+)\.wav$")
RETAKE_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/lines/(\d+)/retake$")
EDIT_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/lines/(\d+)/edit$")
GAP_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/lines/(\d+)/gap$")
EPISODE_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/episode\.(wav|mp3)$")
SRT_RE = re.compile(r"^/api/jobs/([0-9a-f]{12})/episode\.srt$")
SAY_RE = re.compile(r"^/api/pronunciations/([^/]+)$")
CHECK_RE = re.compile(r"^/api/checks/([0-9a-f]{12})$")
TRY_RE = re.compile(r"^/api/checks/([0-9a-f]{12})/try$")
CHECK_WAV_RE = re.compile(r"^/api/checks/([0-9a-f]{12})/words/(\d+)/(wrong|suggestion)\.wav$")
RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")


class Handler(BaseHTTPRequestHandler):
    server_version = "MossStudio/1.0"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    # ----- helpers ----------------------------------------------------------------------

    @property
    def studio(self) -> Studio:
        return self.server.studio

    def _allowed(self) -> bool:
        # Only this Mac can connect. The Host check stops web pages that point their own name at 127.0.0.1.
        if (self.headers.get("Host") or "").lower() in self.server.allowed_hosts:
            return True
        self._json(403, {"error": f"Use http://127.0.0.1:{self.server.server_port} on this Mac."})
        return False

    def _send(self, code: int, mime: str, body: bytes, extra: Optional[dict] = None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Frame-Options", "DENY")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, code: int, data) -> None:
        self._send(code, "application/json", json.dumps(data).encode("utf-8"))

    def _file(self, path: Optional[Path], mime: str, name: str, query: dict) -> None:
        if path is None or not path.is_file():
            self._json(404, {"error": "Not found (or not rendered yet)."})
            return
        size = path.stat().st_size
        start, end = 0, size - 1
        code = 200
        m = RANGE_RE.match(self.headers.get("Range", "").strip())
        if m and (m.group(1) or m.group(2)):
            if m.group(1):
                start = int(m.group(1))
                end = min(int(m.group(2)), size - 1) if m.group(2) else size - 1
            else:
                start = max(size - int(m.group(2)), 0)
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            code = 206
        disposition = "attachment" if query.get("download") else "inline"
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(end - start + 1))
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Disposition", f'{disposition}; filename="{name}"')
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if self.command == "HEAD":
            return
        with path.open("rb") as f:
            f.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = f.read(min(1 << 20, left))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= MAX_REQUEST_BYTES:
            raise ValueError("The request is too large.")
        raw = self.rfile.read(n) if n else b"{}"
        try:
            data = json.loads(raw or b"{}")
        except json.JSONDecodeError as exc:
            raise ValueError(f"The request body isn't valid JSON: {exc.msg}.")
        if not isinstance(data, dict):
            raise ValueError("The request body must be a JSON object.")
        return data

    # ----- routes -----------------------------------------------------------------------

    def do_HEAD(self):
        self.do_GET()

    def do_GET(self):
        if not self._allowed():
            return
        url = urlsplit(self.path)
        path, query = url.path, parse_qs(url.query)
        if path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
        elif path == "/api/jobs":
            self._json(200, {"jobs": self.studio.list_jobs()})
        elif path == "/api/status":
            self._json(200, self.studio.status())
        elif path == "/api/pronunciations":
            self._pronunciations()
        elif path == "/api/voices":
            self._json(200, {"voices": list(self.studio.voices)})
        elif m := JOB_RE.match(path):
            job = self.studio.get_job(m.group(1))
            self._json(200, job) if job else self._json(404, {"error": "No such job (they expire after a day)."})
        elif m := CHECK_RE.match(path):
            check = self.studio.checks.get(m.group(1))
            self._check(200, check) if check else self._no_check()
        elif m := CHECK_WAV_RE.match(path):
            cid, n, which = m.groups()
            self._file(self.studio.checks.audio(cid, int(n), which), "audio/wav", f"moss-{cid}-{n}-{which}.wav", query)
        elif m := LINE_RE.match(path):
            jid, n = m.group(1), int(m.group(2))
            self._file(self.studio.line_path(jid, n), "audio/wav", f"moss-{jid}-line-{n}.wav", query)
        elif m := SRT_RE.match(path):
            jid = m.group(1)
            srt = self.studio.captions(jid)
            if srt is None:
                self._json(404, {"error": "Not found (or not rendered yet)."})
            else:
                disposition = "attachment" if query.get("download") else "inline"
                self._send(200, "application/x-subrip; charset=utf-8", srt.encode("utf-8"),
                           {"Content-Disposition": f'{disposition}; filename="moss-{jid}.srt"'})
        elif m := EPISODE_RE.match(path):
            jid, fmt = m.groups()
            try:
                p = self.studio.episode_path(jid, fmt)
            except Exception as exc:
                print(f"moss-studio: mp3 failed for {jid}: {exc!r}", file=sys.stderr, flush=True)
                self._json(500, {"error": "Couldn't make the MP3."})
                return
            mime = "audio/wav" if fmt == "wav" else "audio/mpeg"
            self._file(p, mime, f"moss-{jid}.{fmt}", query)
        else:
            self._json(404, {"error": "Not found."})

    def _pronunciations(self) -> None:
        self._json(200, {"pronunciations": self.studio.pronunciations.list()})

    def _check(self, code: int, check: dict) -> None:
        self._json(code, {**check, "waiting_for": None if check["status"] == "done" else self.studio.waiting_for})

    def _no_check(self) -> None:
        self._json(404, {"error": "No such word check, or it doesn't list that word (checks expire after a day)."})

    def _cross_site(self) -> bool:
        # Other websites open in a LAN browser must not change anything: no cross-site fetches, and a
        # JSON content type (or DELETE) forces a CORS preflight, which this server never approves.
        if self.headers.get("Sec-Fetch-Site", "").lower() == "cross-site":
            self._json(403, {"error": "Cross-site requests aren't allowed."})
            return True
        return False

    def do_DELETE(self):
        if not self._allowed() or self._cross_site():
            return
        path = urlsplit(self.path).path
        if m := SAY_RE.match(path):
            word = unquote(m.group(1))
            try:
                self.studio.pronunciations.remove(word)
                self._pronunciations()
            except KeyError:
                self._json(404, {"error": f"'{word}' isn't in the pronunciation list."})
            except OSError as exc:
                self._json(500, {"error": f"Couldn't save the pronunciation list: {exc.strerror}."})
            return
        if m := CHECK_RE.match(path):
            try:
                self.studio.checks.delete(m.group(1))
                self._json(200, {"deleted": m.group(1)})
            except KeyError:
                self._no_check()
            return
        m = JOB_RE.match(path)
        if not m:
            self._json(404, {"error": "Not found."})
            return
        try:
            self.studio.delete_job(m.group(1))
        except KeyError:
            self._json(404, {"error": "No such job (they expire after a day)."})
            return
        print(f"moss-studio: job {m.group(1)} deleted by {self.client_address[0]}", flush=True)
        self._json(200, {"deleted": m.group(1)})

    def do_POST(self):
        if not self._allowed() or self._cross_site():
            return
        if self.headers.get_content_type() != "application/json":
            self._json(415, {"error": "Send the request body as JSON (Content-Type: application/json)."})
            return
        path = urlsplit(self.path).path
        try:
            body = self._body()
            for field in ("tone", "quality"):
                if field in body:
                    raise ValueError(f"MOSS Studio has no {field} setting. Leave '{field}' out.")
            if path == "/api/jobs":
                gap = body.get("gap_ms")
                job = self.studio.create_job(
                    str(body.get("script", "")),
                    mode=str(body.get("mode", "auto")),
                    voices=body.get("voices") if isinstance(body.get("voices"), dict) else None,
                    voice=body.get("voice"),
                    gap_ms=None if gap in (None, "") else int(gap),
                )
                print(f"moss-studio: job {job['id']} {job['mode']} {len(job['lines'])} lines "
                      f"from {self.client_address[0]}", flush=True)
                self._json(201, job)
            elif path == "/api/pronunciations":
                self.studio.pronunciations.set(str(body.get("word") or ""), str(body.get("say") or ""))
                self._pronunciations()
            elif path == "/api/checks":
                check = self.studio.checks.create(
                    str(body.get("script", "")),
                    again=body.get("again") is True,
                    mode=str(body.get("mode", "auto")),
                    voices=body.get("voices") if isinstance(body.get("voices"), dict) else None,
                    voice=body.get("voice"))
                print(f"moss-studio: word check {check['id']}: {check['progress']['total']} words "
                      f"from {self.client_address[0]}", flush=True)
                self._check(201, check)
            elif m := TRY_RE.match(path):
                if not isinstance(body.get("spellings"), list):
                    raise ValueError("Give the word and a list of spellings to try.")
                try:
                    self._check(200, self.studio.checks.try_spellings(
                        m.group(1), str(body.get("word") or ""), body["spellings"]))
                except KeyError:
                    self._no_check()
            elif path == "/api/parse":
                self._json(200, self.studio.preview(
                    str(body.get("script", "")),
                    mode=str(body.get("mode", "auto")),
                    voices=body.get("voices") if isinstance(body.get("voices"), dict) else None,
                    voice=body.get("voice")))
            elif m := EDIT_RE.match(path):
                try:
                    self._json(200, self.studio.edit_line(
                        m.group(1), int(m.group(2)), text=str(body.get("text") or "")))
                except (KeyError, IndexError):
                    self._json(404, {"error": "No such job or line."})
            elif m := GAP_RE.match(path):
                if "ms" not in body:
                    raise ValueError("Give the pause after this line in milliseconds, as ms.")
                try:
                    self._json(200, self.studio.set_gap(m.group(1), int(m.group(2)), int(body["ms"])))
                except (KeyError, IndexError):
                    self._json(404, {"error": "No such job, or no line after this one to pause before."})
            elif m := RETAKE_RE.match(path):
                try:
                    self._json(200, self.studio.retake(m.group(1), int(m.group(2))))
                except (KeyError, IndexError):
                    self._json(404, {"error": "No such job or line."})
            else:
                self._json(404, {"error": "Not found."})
        except QueueFull as exc:
            self._json(429, {"error": str(exc)})
        except CheckBusy as exc:
            self._json(409, {"error": str(exc)})
        except OSError as exc:
            if isinstance(exc, ConnectionError):
                raise
            self._json(500, {"error": f"Couldn't save that: {exc.strerror}."})
        except OverflowError:
            self._json(400, {"error": "That number is far too big."})
        except (ScriptError, ValueError, TypeError) as exc:
            self._json(400, {"error": str(exc)})


def make_server(studio: Studio, port: int = PORT) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    server.studio = studio
    port = server.server_port
    server.allowed_hosts = frozenset({f"127.0.0.1:{port}", f"localhost:{port}"})
    return server


def make_listener(which=shutil.which) -> Optional[Listener]:
    """The word check's speech-to-text helper, or None without uv to run it."""
    uv = which("uv")
    if uv is None:
        print("moss-studio: uv isn't installed, so lines won't be word-checked", file=sys.stderr, flush=True)
        return None
    return Listener([uv, "run", "--no-project", "--script", str(HERE / "studio_whisper.py")])


def main():
    parser = argparse.ArgumentParser(description="MOSS Studio: dialog and narration on this Mac.")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not (MODEL / "config.json").exists():
        parser.error(f"the model isn't in {MODEL}.")
    voices = Voices(SUPPORT / "voices", bundled=HERE / "voices")

    def load():
        from moss_engine import MossEngine
        t0 = time.perf_counter()
        print("moss-studio: loading MOSS-TTS...", flush=True)
        engine = MossEngine(MODEL, voices.path)
        print(f"moss-studio: model ready in {time.perf_counter() - t0:.1f}s", flush=True)
        return engine

    studio = Studio(load, CACHE_ROOT, voices.names, listener=make_listener(), busy_elsewhere=caramel_busy,
                    pronunciations=Pronunciations(SUPPORT / "pronunciations.json"),
                    known_words=SUPPORT / "checked-words.json")
    try:
        server = make_server(studio, args.port)
    except OSError as exc:
        parser.error(f"can't use port {args.port} ({exc.strerror}).")
    print(f"moss-studio: listening on http://127.0.0.1:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        studio.shutdown()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MOSS Studio</title>
<style>
  :root {
    --serif: "Linux Libertine", Georgia, Times, "Source Serif Pro", serif;
    --sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    --mono: Menlo, Consolas, "Liberation Mono", monospace;
    --bg: #ffffff; --fg: #202122; --muted: #54595d; --rule: #a2a9b1; --border: #c8ccd1;
    --surface: #f8f9fa; --surface-2: #eaecf0; --link: #41661f; --err: #ba0000; --ok: #14866d;
  }
  [data-theme="dark"] {
    --bg: #101418; --fg: #eaecf0; --muted: #a2a9b1; --rule: #54595d; --border: #404244;
    --surface: #202122; --surface-2: #27292d; --link: #a5c982; --err: #fd7865; --ok: #4fc3a1;
  }
  * { box-sizing: border-box; }
  html, body { margin: 0; background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 15px; line-height: 1.6; }
  main { max-width: 860px; margin: 0 auto; padding: 36px 24px 72px; }
  .top { display: flex; align-items: baseline; justify-content: space-between; border-bottom: 1px solid var(--rule); padding-bottom: 0.15em; margin-bottom: 0.35em; }
  h1, h2 { font-family: var(--serif); font-weight: 400; line-height: 1.3; margin: 0; }
  h1 { font-size: 1.85em; }
  h2 { font-size: 1.4em; margin-top: 1.6em; margin-bottom: 0.5em; padding-bottom: 0.12em; border-bottom: 1px solid var(--rule); }
  .subtitle { color: var(--muted); font-size: 13px; margin: 0 0 1.2em; }
  a, .link-btn { color: var(--link); text-decoration: underline; text-underline-offset: 2px; background: none; border: 0; padding: 0; font: inherit; cursor: pointer; }
  .link-btn:disabled { color: var(--muted); cursor: default; text-decoration: none; }
  .theme-toggle { font-size: 13px; color: var(--muted); }
  .row { display: flex; flex-wrap: wrap; align-items: center; gap: 14px; margin: 0.7em 0; font-size: 14px; }
  .row label { display: inline-flex; align-items: center; gap: 6px; }
  textarea { width: 100%; min-height: 220px; padding: 10px 12px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-family: var(--mono); font-size: 13.5px; line-height: 1.6; resize: vertical; }
  textarea:focus, input:focus, select:focus { outline: 1px solid var(--fg); border-color: var(--fg); }
  input[type="number"], select { padding: 3px 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font-family: var(--sans); font-size: 13px; }
  input[type="number"] { width: 72px; font-family: var(--mono); }
  .muted { color: var(--muted); font-size: 13px; }
  .sep { color: var(--border); }
  code, pre { font-family: var(--mono); font-size: 12.5px; background: var(--surface); border: 1px solid var(--surface-2); }
  code { padding: 1px 4px; }
  pre { padding: 10px 12px; overflow-x: auto; white-space: pre; line-height: 1.5; }
  details { margin: 0.6em 0; font-size: 13.5px; }
  summary { cursor: pointer; color: var(--link); text-decoration: underline; text-underline-offset: 2px; }
  button.primary { background: var(--surface); color: var(--fg); border: 1px solid var(--rule); padding: 6px 18px; font-size: 14px; cursor: pointer; }
  button.primary:hover:not(:disabled) { background: var(--surface-2); }
  button.primary:disabled { opacity: 0.55; cursor: wait; }
  #status { font-size: 13px; color: var(--muted); }
  #status.error, .err { color: var(--err); }
  #speakers { display: flex; flex-wrap: wrap; gap: 8px 18px; }
  #preview { margin: 0.6em 0; }
  #preview table { font-size: 13.5px; }
  #preview caption { text-align: left; padding: 0 0 4px; caption-side: top; }
  #preview tr.para-start td { border-top: 2px solid var(--rule); }
  #previewError { margin: 0.4em 0; font-size: 13.5px; }
  table { width: 100%; border-collapse: collapse; border: 1px solid var(--rule); background: var(--surface); font-size: 14px; }
  th, td { border: 1px solid var(--rule); padding: 5px 8px; vertical-align: middle; text-align: left; }
  th { background: var(--surface-2); font-weight: 400; }
  td.n { font-family: var(--mono); font-size: 12px; color: var(--muted); width: 2.5em; }
  td.who { white-space: nowrap; }
  td.text { width: 100%; }
  td.state { white-space: nowrap; font-size: 13px; color: var(--muted); }
  td.state.done { color: var(--ok); }
  td.state.error { color: var(--err); }
  td.state.rendering { color: var(--fg); }
  td.act { white-space: nowrap; }
  td.act .link-btn + .link-btn { margin-left: 10px; }
  .editor textarea { min-height: 64px; font-family: var(--sans); font-size: 14px; }
  .editor .row { margin: 0.4em 0 0; }
  audio { height: 30px; width: 200px; display: block; }
  #episode audio { width: 100%; height: 36px; margin: 0.4em 0; }
  table.help { width: auto; margin: 0.5em 0; font-size: 13.5px; }
  table.help td:first-child { white-space: nowrap; }
  ul.help { margin: 0.5em 0; padding-left: 1.2em; font-size: 13.5px; }
  ul.help li { margin: 0.2em 0; }
  .spoken { display: block; color: var(--muted); font-size: 12.5px; }
  #says { width: auto; margin: 0.5em 0; }
  input[type="text"] { padding: 3px 6px; border: 1px solid var(--border); background: var(--bg); color: var(--fg); font: inherit; font-size: 13px; }
  .hidden { display: none !important; }
</style>
</head>
<body>
<main>
  <div class="top">
    <h1>MOSS Studio</h1>
    <button type="button" class="link-btn theme-toggle" id="themeBtn">dark</button>
  </div>
  <p class="subtitle">Paste a story or a dialog, hear it read by MOSS on this Mac, and download one file.</p>

  <form id="form">
    <textarea id="script" spellcheck="true" placeholder="The ferry left the harbour just after sunrise.

Nobody spoke. <p:500> Then the engine coughed, and we were moving."></textarea>
    <p class="muted">Story: plain paragraphs, split into short chunks for you. Dialog: one <code>Name: text</code> per line.
      Pauses: <code>&lt;p:500&gt;</code> is half a second. Spell out numbers as words.</p>
    <details><summary>Ways to shape the reading</summary>
      <ul class="help">
        <li>The voice sets the mood. Tags like <code>[serious]</code> are refused, because they would be read aloud.</li>
        <li>Pauses: any length in milliseconds, such as <code>&lt;p:300&gt;</code> or <code>&lt;p:1500&gt;</code>.</li>
        <li>Punctuation matters: <code>!</code>, <code>?</code> and a trailing <code>...</code> all change the reading.</li>
        <li>In a dialog, each name gets its own voice. Choose them below the script.</li>
        <li>To add a voice, put a WAV of one person speaking for 3 to 60 seconds in
          <code>~/Library/Application Support/moss-studio/voices</code> and reload this page. The file name becomes the voice's name.
          Only use a real person's voice with their permission.</li>
      </ul>
    </details>

    <div class="row">
      <label>Mode <select id="mode"><option value="auto">Auto</option><option value="dialog">Dialog</option><option value="narration">Narration</option></select></label>
      <span class="muted" id="detected"></span>
    </div>
    <div class="row" id="dialogOpts"><div id="speakers"></div></div>
    <div class="row hidden" id="narrOpts"><label>Voice <select id="narrVoice"></select></label></div>
    <div id="preview" class="hidden">
      <p class="err hidden" id="previewError" role="alert"></p>
      <table id="previewTable" class="hidden">
        <caption class="muted">What will be spoken, line by line (speaker names aren't read aloud)</caption>
        <thead><tr><th>#</th><th>Who</th><th>Will say</th></tr></thead>
        <tbody id="previewLines"></tbody>
      </table>
    </div>
    <div class="row">
      <label>Gap <input type="number" id="gap" min="0" max="3000" step="50" placeholder="auto"> ms</label>
    </div>
    <div class="row">
      <button type="submit" class="primary" id="renderBtn">Render</button>
      <button type="button" class="primary" id="checkBtn" title="Say the script's uncommon words one by one and list the ones that come out wrong">Check words first</button>
      <span id="status" role="status" aria-live="polite"></span>
    </div>
  </form>

  <section id="check" class="hidden">
    <h2>Word check</h2>
    <p class="row"><span id="checkStatus" role="status" aria-live="polite" class="muted"></span>
      <button type="button" class="link-btn" id="checkStop">cancel</button></p>
    <table id="checkTable" class="hidden"><thead><tr><th>Word</th><th>Heard as</th><th>Say it as</th><th></th></tr></thead><tbody id="checkRows"></tbody></table>
    <p class="muted">Each word was said on its own, so a word can still go wrong inside a sentence, and some listed here are fine: play them to decide.
      A spelling shown was heard right twice. Nothing changes until you press <em>use it</em>.</p>
  </section>

  <section id="result" class="hidden">
    <h2>Lines</h2>
    <table><thead><tr><th>#</th><th>Who</th><th>Text</th><th>State</th><th>Listen</th><th></th></tr></thead><tbody id="lines"></tbody></table>
    <div id="episode" class="hidden">
      <h2>Episode</h2>
      <audio controls preload="none" id="epAudio"></audio>
      <div class="row"><span id="epInfo" class="muted"></span>
        <a id="dlWav" href="#">Download WAV</a><span class="sep">|</span><a id="dlMp3" href="#">Download MP3</a>
        <span class="sep">|</span><a id="dlSrt" href="#">Download captions (SRT)</a></div>
    </div>
  </section>

  <h2>Pronunciations</h2>
  <details id="sayBox"><summary>Words to say differently</summary>
    <p class="muted">The voice guesses from spelling. Give a word or phrase and a spelling that sounds right; only the voice sees it,
      so captions keep the real word. It applies to every script, from the next render or retake.</p>
    <table id="says" class="hidden"><thead><tr><th>Word</th><th>Say it as</th><th></th></tr></thead><tbody id="sayRows"></tbody></table>
    <form id="sayForm" class="row">
      <label>Word <input type="text" id="sayWord" maxlength="80" placeholder="Armageddon" required></label>
      <label>Say it as <input type="text" id="sayAs" maxlength="160" placeholder="Arma ghedden" required></label>
      <button type="submit" class="primary">Save</button>
      <span id="sayError" class="err" role="alert"></span>
    </form>
  </details>

  <h2>API</h2>
  <details><summary>Use it from a script</summary>
    <p>The page uses the same JSON API. Create a job, poll until <code>status</code> is <code>done</code>, then fetch the file.</p>
<pre>curl -s http://127.0.0.1:7862/api/jobs -H 'Content-Type: application/json' -d '{
  "script": "Maria: Hi there.\nJames: Hey!",
  "voices": {"Maria": "narrator", "James": "narrator-2"}
}'
# → {"id": "a1b2c3d4e5f6", "status": "queued", ...}

curl -s http://127.0.0.1:7862/api/jobs/a1b2c3d4e5f6        # status, progress, lines
curl -s -X POST http://127.0.0.1:7862/api/jobs/a1b2c3d4e5f6/lines/2/retake \
     -H 'Content-Type: application/json' -d '{}'
curl -s -X POST http://127.0.0.1:7862/api/jobs/a1b2c3d4e5f6/lines/2/edit \
     -H 'Content-Type: application/json' -d '{"text": "New words here."}'
curl -o episode.mp3 http://127.0.0.1:7862/api/jobs/a1b2c3d4e5f6/episode.mp3
curl -o episode.srt http://127.0.0.1:7862/api/jobs/a1b2c3d4e5f6/episode.srt</pre>
    <p>Fields for <code>POST /api/jobs</code>: <code>script</code> (required), <code>mode</code> auto|dialog|narration,
      <code>voices</code> {name: voice} for dialog, <code>voice</code> for narration, <code>gap_ms</code> 0–3000.
      <code>GET /api/voices</code> lists the voices.
      <code>GET</code>, <code>POST {word, say}</code> and <code>DELETE /api/pronunciations/{word}</code> manage the pronunciation list.
      <code>POST /api/checks</code> (same fields as a job, plus <code>again</code>) checks a script's uncommon words; poll
      <code>GET /api/checks/{id}</code>, test spellings with <code>POST /api/checks/{id}/try {word, spellings}</code>, stop it with <code>DELETE</code>.
      Jobs and files are deleted after a day.</p>
  </details>
</main>
<script>
const $ = id => document.getElementById(id);
let VOICES = [], mapping = {}, job = null, timer = null;
const rows = new Map();

function setTheme(t) {
  document.documentElement.dataset.theme = t;
  $('themeBtn').textContent = t === 'dark' ? 'light' : 'dark';
  localStorage.setItem('moss-theme', t);
}
setTheme(localStorage.getItem('moss-theme') || (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'));
$('themeBtn').onclick = () => setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');

function option(sel, value, label, selected) {
  const o = document.createElement('option'); o.value = value; o.textContent = label; o.selected = !!selected; sel.append(o);
}

let previewSeq = 0, previewTimer = null;
function schedulePreview() { clearTimeout(previewTimer); previewTimer = setTimeout(refreshPreview, 300); }

// The server parses with the same code a render uses, so the preview can't disagree with the result.
async function refreshPreview() {
  const script = $('script').value;
  const seq = ++previewSeq;
  if (!script.trim()) { showPreview(null); return; }
  const body = {script, mode: $('mode').value, voices: mapping, voice: $('narrVoice').value};
  try { const p = await api('/api/parse', body); if (seq === previewSeq) showPreview(p); }
  catch (e) { if (seq === previewSeq) showPreview(null, e.message); }
}

function showPreview(p, error) {
  $('previewError').textContent = error || '';
  $('previewError').classList.toggle('hidden', !error);
  $('preview').classList.toggle('hidden', !p && !error);
  $('previewTable').classList.toggle('hidden', !p);
  const tbody = $('previewLines'); tbody.replaceChildren();
  if (!p) {
    $('detected').textContent = '';
    $('dialogOpts').classList.add('hidden');
    $('narrOpts').classList.toggle('hidden', $('mode').value !== 'narration');
    return;
  }
  const dialog = p.mode === 'dialog';
  const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
  $('detected').textContent = dialog ? `Conversation: ${plural(p.speakers.length, 'speaker')}, ${plural(p.lines.length, 'line')}`
                                     : `One voice: ${plural(p.lines.length, 'chunk')}`;
  $('dialogOpts').classList.toggle('hidden', !dialog);
  $('narrOpts').classList.toggle('hidden', dialog);
  const box = $('speakers'); box.replaceChildren();
  for (const sp of p.speakers) {
    mapping[sp.name] = sp.voice;
    const label = document.createElement('label'); label.append(sp.name + ' →');
    const sel = document.createElement('select');
    VOICES.forEach(v => option(sel, v, v, v === sp.voice));
    sel.onchange = () => { mapping[sp.name] = sel.value; schedulePreview(); };
    label.append(sel); box.append(label);
  }
  let para = null;
  for (const l of p.lines) {
    const tr = document.createElement('tr');
    if (!dialog && para !== null && l.paragraph !== para) tr.className = 'para-start';
    para = l.paragraph;
    for (const [cls, text] of [['n', l.n], ['who', `${l.speaker || 'Narrator'} (${l.voice})`], ['text', l.text]]) {
      const td = document.createElement('td'); td.className = cls; td.textContent = text; tr.append(td);
      if (cls === 'text') showSpoken(td, l);
    }
    tbody.append(tr);
  }
}
$('script').addEventListener('input', schedulePreview);
for (const id of ['mode', 'narrVoice']) $(id).addEventListener('change', schedulePreview);

function status(text, isError) { $('status').textContent = text; $('status').className = isError ? 'error' : ''; }
function fmt(s) { return s == null ? '' : (s >= 60 ? `${Math.floor(s / 60)}:${String(Math.round(s % 60)).padStart(2, '0')}` : `${s.toFixed(1)} s`); }

function showSpoken(cell, line) {
  if (!line.spoken) return;
  const s = document.createElement('span'); s.className = 'spoken'; s.textContent = `Said as: ${line.spoken}`; cell.append(s);
}

function showSays(d) {
  $('sayError').textContent = '';
  $('says').classList.toggle('hidden', !d.pronunciations.length);
  $('sayRows').replaceChildren(...d.pronunciations.map(({word, say}) => {
    const tr = document.createElement('tr');
    for (const text of [word, say]) { const td = document.createElement('td'); td.textContent = text; tr.append(td); }
    const act = document.createElement('td'); act.className = 'act';
    const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'link-btn'; btn.textContent = 'remove';
    btn.setAttribute('aria-label', `remove ${word}`);
    btn.onclick = () => changeSays(`/api/pronunciations/${encodeURIComponent(word)}`, undefined, 'DELETE');
    act.append(btn); tr.append(act);
    return tr;
  }));
}

async function changeSays(path, body, method) {
  try { showSays(await api(path, body, method)); schedulePreview(); return true; }
  catch (e) { $('sayError').textContent = e.message; return false; }
}

$('sayForm').onsubmit = async (e) => {
  e.preventDefault();
  if (await changeSays('/api/pronunciations', {word: $('sayWord').value, say: $('sayAs').value})) { $('sayForm').reset(); $('sayWord').focus(); }
};

let check = null, checkTimer = null;
const usedWords = new Map(), typedSays = new Map();

function playLink(url, label) {
  const b = document.createElement('button'); b.type = 'button'; b.className = 'link-btn'; b.textContent = 'play';
  b.setAttribute('aria-label', label);
  b.onclick = () => new Audio(url + '?t=' + Date.now()).play();
  return b;
}

function checkRow(w) {
  const tr = document.createElement('tr'); tr.dataset.shows = JSON.stringify(w);
  const [word, heard, say, act] = ['', '', '', 'act'].map(c => { const td = document.createElement('td'); td.className = c; tr.append(td); return td; });
  word.textContent = w.word;
  if (w.status === 'error') { heard.className = 'err'; heard.textContent = w.error; return tr; }
  heard.append(`${w.heard || '(nothing)'} `, playLink(w.wrong_url, `play ${w.word} as it is said now`));
  const input = document.createElement('input'); input.type = 'text'; input.maxLength = 160; input.value = typedSays.get(w.word) || usedWords.get(w.word) || w.suggestion || '';
  input.placeholder = 'your spelling'; input.setAttribute('aria-label', `how to say ${w.word}`);
  say.append(input, ' ');
  if (w.suggestion) say.append(playLink(w.suggestion_url, `play ${w.suggestion}`));
  const last = w.tried[w.tried.length - 1];
  if (last && !last.ok) { const s = document.createElement('span'); s.className = 'spoken'; s.textContent = `“${last.say}” was heard as “${last.heard}”`; say.append(s); }
  const test = document.createElement('button'); test.type = 'button'; test.className = 'link-btn'; test.textContent = 'test';
  test.onclick = async () => {
    if (!input.value.trim()) return;
    test.disabled = true;
    typedSays.set(w.word, input.value);
    try { showCheck(await api(`/api/checks/${check.id}/try`, {word: w.word, spellings: [input.value]})); pollCheck(); }
    catch (e) { $('checkStatus').textContent = e.message; test.disabled = false; }
  };
  const use = document.createElement('button'); use.type = 'button'; use.className = 'link-btn'; use.textContent = usedWords.has(w.word) ? 'saved' : 'use it';
  use.onclick = async () => {
    if (!input.value.trim()) return;
    if (await changeSays('/api/pronunciations', {word: w.word, say: input.value})) { usedWords.set(w.word, input.value); use.textContent = 'saved'; }
    else $('checkStatus').textContent = $('sayError').textContent;
  };
  act.append(test, use);
  return tr;
}

function showCheck(c) {
  check = c;
  $('check').classList.remove('hidden');
  const busy = c.status !== 'done', p = c.progress, n = c.words.length;
  $('checkBtn').disabled = busy;
  $('checkStop').classList.toggle('hidden', !busy);
  $('checkStatus').textContent = busy ? (c.waiting_for ? `Waiting for ${c.waiting_for} to finish…` : p.done < p.total ? `Checked ${p.done} of ${p.total} uncommon words…` : 'Testing a spelling…')
    : !p.total ? 'No new uncommon words to check.' : `Checked ${p.total} uncommon words: ${n ? `${n} may come out wrong.` : 'all fine.'}`;
  $('checkTable').classList.toggle('hidden', !n);
  // Leave unchanged rows alone, so a spelling being typed survives the next poll.
  const old = new Map([...$('checkRows').children].map(tr => [tr.dataset.shows, tr]));
  $('checkRows').replaceChildren(...c.words.map(w => old.get(JSON.stringify(w)) || checkRow(w)));
  try { localStorage.setItem('wordCheck', c.id); } catch (e) {}
}

async function pollCheck() {
  clearTimeout(checkTimer);
  if (!check) return;
  const id = check.id;
  try {
    const c = await api(`/api/checks/${id}`);
    if (!check || check.id !== id) return;
    showCheck(c);
    if (c.status !== 'done') checkTimer = setTimeout(pollCheck, 1500);
  } catch (e) { $('checkStatus').textContent = e.message; checkTimer = setTimeout(pollCheck, 5000); }
}

$('checkBtn').onclick = async () => {
  if (!$('script').value.trim()) return;
  $('checkBtn').disabled = true;
  try {
    showCheck(await api('/api/checks', {script: $('script').value, mode: $('mode').value, voices: mapping, voice: $('narrVoice').value}));
    pollCheck();
  } catch (e) { $('check').classList.remove('hidden'); $('checkStatus').textContent = e.message; $('checkBtn').disabled = false; }
};
$('checkStop').onclick = async () => {
  clearTimeout(checkTimer);
  try { await api(`/api/checks/${check.id}`, undefined, 'DELETE'); } catch (e) {}
  check = null; $('check').classList.add('hidden'); $('checkBtn').disabled = false;
};

async function api(path, body, method) {
  const res = await fetch(path, body === undefined ? {method: method || 'GET'} : {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
  let data = {};
  try { data = await res.json(); } catch (e) {}
  if (!res.ok) throw new Error(data.error || `Request failed (${res.status}).`);
  return data;
}

function renderJob(j) {
  job = j;
  $('result').classList.remove('hidden');
  const tbody = $('lines');
  if (tbody.dataset.job !== j.id) { tbody.replaceChildren(); rows.clear(); tbody.dataset.job = j.id; }
  for (const l of j.lines) {
    let r = rows.get(l.n);
    if (!r) {
      const tr = document.createElement('tr');
      const cells = ['n', 'who', 'text', 'state', 'listen', 'act'].map(c => { const td = document.createElement('td'); td.className = c; tr.append(td); return td; });
      const [n, who, text, state, listen, act] = cells;
      n.textContent = l.n;
      who.title = l.voice;
      const btn = document.createElement('button'); btn.type = 'button'; btn.className = 'link-btn'; btn.textContent = 'retake';
      btn.onclick = () => retake(l.n);
      const edit = document.createElement('button'); edit.type = 'button'; edit.className = 'link-btn'; edit.textContent = 'edit';
      edit.onclick = () => openEditor(l.n);
      act.append(btn, edit);
      r = {tr, who, text, state, listen, btn, edit, seed: null, editing: false, line: l};
      rows.set(l.n, r); tbody.append(tr);
    }
    r.line = l;
    if (!r.editing) {
      r.who.textContent = l.speaker || 'Narrator';
      r.text.textContent = l.text; showSpoken(r.text, l);
    }
    r.state.className = 'state ' + (l.warning ? 'error' : l.status);
    r.state.textContent = l.status === 'done' ? fmt(l.duration) + (l.warning ? ' · check' : '') : l.status;
    r.state.title = l.error || l.warning || '';
    r.btn.disabled = l.status === 'queued' || l.status === 'rendering';
    if (l.status === 'done' && r.seed !== l.seed) {
      r.listen.replaceChildren();
      const a = document.createElement('audio'); a.controls = true; a.preload = 'none'; a.src = `${l.url}?s=${l.seed}`;
      r.listen.append(a); r.seed = l.seed;
    } else if (l.status !== 'done' && r.seed !== null) { r.listen.replaceChildren(); r.seed = null; }
  }
  const ep = j.episode;
  $('episode').classList.toggle('hidden', !ep);
  if (ep) {
    const stamp = `?v=${j.lines.map(l => l.seed).join('-')}`;
    if ($('epAudio').dataset.stamp !== stamp) { $('epAudio').src = ep.wav + stamp; $('epAudio').dataset.stamp = stamp; }
    $('epInfo').textContent = `${fmt(ep.duration)} · ${j.lines.length} ${j.mode === 'dialog' ? 'lines' : 'chunks'}`;
    $('dlWav').href = ep.wav + '?download=1';
    $('dlMp3').href = ep.mp3 + '?download=1';
    $('dlSrt').href = ep.srt + '?download=1';
  }
  const p = j.progress;
  if (j.status === 'done') status(`Done: ${p.total} of ${p.total} rendered.`);
  else if (j.status === 'error') status(j.error || `${p.total - p.done} line(s) failed. Hover the state for details, or retake.`, true);
  else if (j.waiting_for) status(`Waiting for ${j.waiting_for} to finish: the two don't fit in memory together. ${p.done} of ${p.total} rendered.`);
  else status(`Rendering ${p.done} of ${p.total}…${p.done === 0 ? ' (the first line also loads the model)' : ''}`);
  $('renderBtn').disabled = j.status === 'queued' || j.status === 'rendering';
}

async function poll() {
  clearTimeout(timer);
  if (!job) return;
  try {
    const j = await api(`/api/jobs/${job.id}`);
    renderJob(j);
    if (j.status === 'queued' || j.status === 'rendering') timer = setTimeout(poll, 1000);
  } catch (e) { status(e.message, true); $('renderBtn').disabled = false; timer = setTimeout(poll, 5000); }
}

function openEditor(n) {
  const r = rows.get(n);
  if (r.editing) return;
  r.editing = true;
  const l = r.line;
  const box = document.createElement('div'); box.className = 'editor';
  const ta = document.createElement('textarea'); ta.value = l.text;
  const row = document.createElement('div'); row.className = 'row';
  const save = document.createElement('button'); save.type = 'button'; save.className = 'primary'; save.textContent = 'Save and re-render';
  const cancel = document.createElement('button'); cancel.type = 'button'; cancel.className = 'link-btn'; cancel.textContent = 'cancel';
  const close = () => { r.editing = false; r.text.textContent = r.line.text; showSpoken(r.text, r.line); };
  cancel.onclick = close;
  save.onclick = async () => {
    save.disabled = true;
    try {
      const j = await api(`/api/jobs/${job.id}/lines/${n}/edit`, {text: ta.value});
      r.editing = false; renderJob(j); poll();
    } catch (e) { status(e.message, true); save.disabled = false; }
  };
  ta.addEventListener('keydown', e => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) save.click(); if (e.key === 'Escape') close(); });
  row.append(save, cancel);
  box.append(ta, row);
  r.text.replaceChildren(box);
  ta.focus();
}

async function retake(n) {
  try { renderJob(await api(`/api/jobs/${job.id}/lines/${n}/retake`, {})); poll(); }
  catch (e) { status(e.message, true); }
}

$('form').onsubmit = async (e) => {
  e.preventDefault();
  const script = $('script').value;
  if (!script.trim()) return;
  const body = {script, mode: $('mode').value,
                voices: mapping, voice: $('narrVoice').value};
  if ($('gap').value !== '') body.gap_ms = Number($('gap').value);
  $('renderBtn').disabled = true;
  status('Sending…');
  try { renderJob(await api('/api/jobs', body)); poll(); }
  catch (err) { status(err.message, true); $('renderBtn').disabled = false; }
};

try {  // a check goes on without the page: show it again
  const id = localStorage.getItem('wordCheck');
  if (id) api(`/api/checks/${id}`).then(c => { showCheck(c); pollCheck(); }).catch(() => localStorage.removeItem('wordCheck'));
} catch (e) {}
api('/api/pronunciations').then(showSays).catch(e => { $('sayError').textContent = e.message; });
api('/api/voices').then(d => {
  VOICES = d.voices;
  d.voices.forEach(v => option($('narrVoice'), v, v));
  refreshPreview();
}).catch(e => status(e.message, true));
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
