#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["mcp>=2.4,<3"]
# ///
"""MOSS Studio as an MCP server (stdio), for Claude Code and Claude Desktop.

A thin client of the Studio HTTP API: it renders nothing itself. Settings (environment):
  MOSS_STUDIO_URL       default http://127.0.0.1:7862
  MOSS_STUDIO_SAVE_DIR  where save_episode writes, default ~/Downloads/MOSS Studio
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Literal, Optional

from mcp.server.mcpserver import Context, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations

DEFAULT_URL = "http://127.0.0.1:7862"
DEFAULT_SAVE_DIR = "~/Downloads/MOSS Studio"
DEFAULT_WAIT = 50          # seconds; keeps each call well inside client tool timeouts
MAX_WAIT = 600
POLL_S = 1.0
JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
Format = Literal["mp3", "wav", "srt"]

INSTRUCTIONS = """\
MOSS Studio turns a script into speech with the MOSS-TTS v1.5 model running on the user's Mac. It only answers on that Mac.
Each voice copies a short clip; list_voices names them. "narrator" is the default and suits audiobooks.

Script formats
- Narration (one voice): plain paragraphs separated by blank lines.
- Dialog: one `Name: text` per line. Each speaker keeps one voice; by default they take turns through the voices in order
  (override with voices={"Name": "narrator-2"}).
- Pauses: <p:500> is half a second; any length in milliseconds works, within about a fifth.
- There are no tones. A tag such as `[serious]` is refused. Words and punctuation set the mood.
- Spell out numbers, dates, symbols and abbreviations as words ("twenty twenty-six", "forty percent"). Other brackets are
  read aloud.
- Paste words as they are normally spelled: this model says most rare words right, and phonetic symbols make it worse.

Workflow
1. preview_script to see exactly what will be spoken, by whom (renders nothing).
   For a long script (a story, a chapter), run check_words next: it says each uncommon word alone and lists the ones the
   voice gets wrong, before hours of rendering. Save good spellings with set_pronunciation.
2. render_episode. A call waits up to wait_seconds; if it returns while still rendering, call get_job with
   wait_seconds to keep waiting. A minute of speech takes about a minute. If waiting_for names
   another app, jobs here wait until it has finished, because both models don't fit in memory.
3. Studio transcribes each take and compares it with the script, and retries takes with wrong words or a
   stray sound (an "um", a false start). A line that still has a "warning" says what was heard, or when the sound is: retake_line it (new random take), or respell a word the voice can't
   say with edit_line. The listener mishears rare names too, so a warning can be a false alarm. edit_line changes a line's
   words and re-renders only that line. set_gap changes the pause after one line (gap_after_ms) and
   only re-joins the episode, so it is instant: use it for pacing, e.g. a beat before a punchline.
   A word the voice always gets wrong: set_pronunciation("Siobhan", "Shiv-awn") respells it for the voice
   in every script from then on (captions and the word check keep the real word), then retake_line.
4. save_episode writes mp3/wav/srt (captions) to a local folder and returns the paths.
Jobs are kept for 24 hours. list_jobs finds earlier ones; delete_job cancels a job that is still rendering
(the model renders one line at a time for everyone, so a long mistaken job blocks the rest) and deletes it.
"""

server = MCPServer("moss-studio", instructions=INSTRUCTIONS)


def _base() -> str:
    return os.environ.get("MOSS_STUDIO_URL", DEFAULT_URL).rstrip("/")


def _http(method: str, path: str, body: Optional[dict]) -> bytes:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(_base() + path, data=data, method=method,
                                 headers={"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read()).get("error")
        except ValueError:
            msg = None
        raise ToolError(msg or f"MOSS Studio answered HTTP {e.code} for {path}.") from None
    except (urllib.error.URLError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise ToolError(f"Can't reach MOSS Studio at {_base()} ({reason}). It only answers on "
                        "the Mac it runs on; check that the server is running (MOSS Studio menu-bar app).") from None


async def _call(method: str, path: str, body: Optional[dict] = None, *, raw: bool = False):
    data = await asyncio.to_thread(_http, method, path, body)
    return data if raw else json.loads(data)


def _job_path(job_id: str) -> str:
    if not JOB_ID_RE.match(job_id or ""):
        raise ToolError(f"'{job_id}' isn't a job id.")
    return f"/api/jobs/{job_id}"


def _check_path(check_id: str) -> str:
    if not JOB_ID_RE.match(check_id or ""):
        raise ToolError(f"'{check_id}' isn't a word check id.")
    return f"/api/checks/{check_id}"


def _summary(job: dict) -> dict:
    lines = []
    for l in job["lines"]:
        line = {k: l[k] for k in ("n", "speaker", "voice", "text", "status", "duration", "seed")}
        line["gap_after_ms"] = l.get("gap_after_ms")
        line.update({k: l[k] for k in ("spoken", "warning", "error") if l.get(k)})
        if l["status"] == "done" and not l.get("checked"):
            line["words_checked"] = False
        lines.append(line)
    status = job["status"]
    if status == "done":
        hint = ("Done. Retake any line with a warning (retake_line), change words with edit_line, "
                "then save with save_episode.")
        unchecked = sum("words_checked" in l for l in lines)
        if unchecked:
            hint += (f" The words of {unchecked} line(s) were not checked against the script, so no warning there "
                     "doesn't mean they are right.")
    elif status == "error":
        hint = "Some lines failed (see their errors): retake_line or edit_line them."
    else:
        waiting = f", waiting for {job['waiting_for']} to finish" if job.get("waiting_for") else ""
        hint = f"Still {status}{waiting}: call get_job('{job['id']}', wait_seconds=...) to keep waiting."
    out = {"id": job["id"], "status": status, "mode": job["mode"],
           "progress": job["progress"],
           "episode_duration": (job.get("episode") or {}).get("duration"), "lines": lines, "next": hint}
    if job.get("error"):
        out["error"] = job["error"]
    return out


async def _wait(job: dict, wait_seconds: int, ctx: Optional[Context]) -> dict:
    deadline = time.monotonic() + max(0, min(int(wait_seconds), MAX_WAIT))
    path = _job_path(job["id"])

    async def report(j):
        if ctx is not None:
            p = j["progress"]
            await ctx.report_progress(p["done"], p["total"], f"{p['done']} of {p['total']} lines rendered")

    while job["status"] in ("queued", "rendering") and time.monotonic() < deadline:
        await report(job)
        await asyncio.sleep(POLL_S)
        job = await _call("GET", path)
    await report(job)
    return _summary(job)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def list_voices() -> dict:
    """List the voices MOSS Studio can speak in, the default first."""
    return await _call("GET", "/api/voices")


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def preview_script(script: str, mode: Literal["auto", "dialog", "narration"] = "auto",
                         voices: Optional[dict[str, str]] = None,
                         voice: Optional[str] = None) -> dict:
    """Show how MOSS Studio will read a script, line by line (speaker, voice, words), without
    rendering. Use it before render_episode. mode "auto" picks dialog when every line is `Name: text`.
    voices maps dialog speakers to voices; voice is the narrator's voice."""
    body = {"script": script, "mode": mode, "voices": voices or {}}
    if voice:
        body["voice"] = voice
    return await _call("POST", "/api/parse", body)


@server.tool()
async def render_episode(script: str, ctx: Context, mode: Literal["auto", "dialog", "narration"] = "auto",
                         voices: Optional[dict[str, str]] = None, voice: Optional[str] = None,
                         gap_ms: Optional[int] = None, wait_seconds: int = DEFAULT_WAIT) -> dict:
    """Render a dialog or narration script to speech. Waits up to wait_seconds (max 600) and returns the job:
    status, per-line results (a "warning" means the take probably glitched) and the episode duration when done.
    gap_ms overrides the pause between lines (default 350 dialog, 300 narration, doubled between paragraphs)."""
    body = {"script": script, "mode": mode, "voices": voices or {}}
    if voice:
        body["voice"] = voice
    if gap_ms is not None:
        body["gap_ms"] = gap_ms
    job = await _call("POST", "/api/jobs", body)
    return await _wait(job, wait_seconds, ctx)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def get_job(job_id: str, ctx: Context, wait_seconds: int = 0) -> dict:
    """Get a render job's status and lines, optionally waiting up to wait_seconds (max 600) for it to finish."""
    return await _wait(await _call("GET", _job_path(job_id)), wait_seconds, ctx)


@server.tool()
async def retake_line(job_id: str, line: int, ctx: Context, wait_seconds: int = DEFAULT_WAIT) -> dict:
    """Re-render one line (numbered from 1) with a new random take, e.g. one with a warning or that sounded off.
    The episode is rebuilt automatically."""
    await _call("POST", f"{_job_path(job_id)}/lines/{int(line)}/retake", {})
    return await _wait(await _call("GET", _job_path(job_id)), wait_seconds, ctx)


@server.tool()
async def edit_line(job_id: str, line: int, text: str, ctx: Context, wait_seconds: int = DEFAULT_WAIT) -> dict:
    """Change one line's words (numbered from 1) and re-render just that line."""
    await _call("POST", f"{_job_path(job_id)}/lines/{int(line)}/edit", {"text": text})
    return await _wait(await _call("GET", _job_path(job_id)), wait_seconds, ctx)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def list_jobs() -> dict:
    """List the render jobs MOSS Studio still keeps (24 hours), newest first: id, status, progress, a title
    taken from the first line, and the episode duration when done. Use it to find a job id again."""
    return await _call("GET", "/api/jobs")


@server.tool(annotations=ToolAnnotations(destructive_hint=True))
async def delete_job(job_id: str) -> dict:
    """Cancel a render job (lines not yet rendered are skipped) and delete it with its audio. Can't be undone."""
    return await _call("DELETE", _job_path(job_id))


@server.tool()
async def set_gap(job_id: str, line: int, ms: int) -> dict:
    """Set the pause after one line (numbered from 1; not the last line), 0 to 3000 milliseconds. Nothing is
    re-rendered: the episode is re-joined at once. Each line's current pause is its gap_after_ms."""
    await _call("POST", f"{_job_path(job_id)}/lines/{int(line)}/gap", {"ms": int(ms)})
    return _summary(await _call("GET", _job_path(job_id)))


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def list_pronunciations() -> dict:
    """List the saved pronunciations: words or phrases, and the respelling the voice reads instead."""
    return await _call("GET", "/api/pronunciations")


@server.tool()
async def set_pronunciation(word: str, say: str) -> dict:
    """Save how to say a word or phrase the voice gets wrong, as a respelling, e.g. word "Siobhan", say
    "Shiv-awn". It replaces an earlier entry for that word and applies to every script, from the next render
    or retake. Only the voice sees it, so scripts should keep the real spelling."""
    return await _call("POST", "/api/pronunciations", {"word": word, "say": say})


@server.tool(annotations=ToolAnnotations(destructive_hint=True))
async def remove_pronunciation(word: str) -> dict:
    """Remove a word or phrase from the saved pronunciations."""
    return await _call("DELETE", "/api/pronunciations/" + urllib.parse.quote(word, safe=""))


async def _wait_check(check: dict, wait_seconds: int, ctx: Optional[Context]) -> dict:
    deadline = time.monotonic() + max(0, min(int(wait_seconds), MAX_WAIT))
    path = f"/api/checks/{check['id']}"
    while check["status"] != "done" and time.monotonic() < deadline:
        if ctx is not None:
            p = check["progress"]
            await ctx.report_progress(p["done"], p["total"], f"{p['done']} of {p['total']} words checked")
        await asyncio.sleep(POLL_S)
        check = await _call("GET", path)
    words = []
    for w in check["words"]:
        word = {k: w[k] for k in ("word", "status", "heard", "suggestion")}
        word["tried"] = [f"{t['say']} -> {'right' if t['ok'] else t['heard']}" for t in w["tried"]]
        if w["error"]:
            word["error"] = w["error"]
        words.append(word)
    if check["status"] != "done":
        waiting = f", waiting for {check['waiting_for']} to finish" if check.get("waiting_for") else ""
        hint = f"Still checking{waiting}: call get_word_check('{check['id']}', wait_seconds=...) to keep waiting."
    elif words:
        hint = ("Save each good suggestion with set_pronunciation (it was heard right twice). For a word without one, think "
                "of how it sounds and test spellings with try_spellings, e.g. 'Arma ghedden'. Some may be false alarms: "
                "skip a word if what was heard sounds the same.")
    else:
        hint = "No problems found. A word can still go wrong inside a sentence, so check warnings after rendering."
    return {"id": check["id"], "status": check["status"], "progress": check["progress"], "words": words, "next": hint}


@server.tool()
async def check_words(script: str, ctx: Context, mode: Literal["auto", "dialog", "narration"] = "auto",
                      voices: Optional[dict[str, str]] = None, voice: Optional[str] = None,
                      again: bool = False, wait_seconds: int = DEFAULT_WAIT) -> dict:
    """Before rendering a long script: say each of its uncommon words alone and list the ones the voice gets wrong, each
    with a tested respelling where one was found. Use the same mode and voices as the render. A 5,000-word story
    takes a while; it runs on in Studio, so keep waiting with get_word_check. Words in the
    pronunciation list are skipped, and so are words that passed before unless again is true. It saves nothing."""
    body = {"script": script, "mode": mode, "again": again, "voices": voices or {}}
    if voice:
        body["voice"] = voice
    return await _wait_check(await _call("POST", "/api/checks", body), wait_seconds, ctx)


@server.tool(annotations=ToolAnnotations(read_only_hint=True))
async def get_word_check(check_id: str, ctx: Context, wait_seconds: int = 0) -> dict:
    """Progress and results of a word check, waiting up to wait_seconds for it to finish."""
    return await _wait_check(await _call("GET", _check_path(check_id)), wait_seconds, ctx)


@server.tool()
async def try_spellings(check_id: str, word: str, spellings: list[str], ctx: Context,
                        wait_seconds: int = DEFAULT_WAIT) -> dict:
    """Test up to 8 respellings of a word that a word check lists. Each is said and listened to, twice if the first take is
    right; the first that works becomes the word's suggestion. Save it with set_pronunciation."""
    check = await _call("POST", f"{_check_path(check_id)}/try", {"word": word, "spellings": spellings})
    return await _wait_check(check, wait_seconds, ctx)


@server.tool(annotations=ToolAnnotations(destructive_hint=True))
async def cancel_word_check(check_id: str) -> dict:
    """Stop a word check and forget its results. Words that already passed stay remembered."""
    return await _call("DELETE", _check_path(check_id))


def _safe_name(name: Optional[str], job_id: str) -> str:
    cleaned = re.sub(r"[^\w .()-]+", "-", name or "").strip(" .-")[:100]
    return cleaned or f"moss-{job_id}"


def _write_new(folder: Path, name: str, ext: str, data: bytes) -> Path:
    for i in range(1, 1000):
        path = folder / (f"{name}.{ext}" if i == 1 else f"{name} ({i}).{ext}")
        try:
            with open(path, "xb") as f:
                f.write(data)
            return path
        except FileExistsError:
            continue
    raise ToolError(f"Too many files called {name}.{ext} in {folder}.")


@server.tool()
async def save_episode(job_id: str, formats: Optional[list[Format]] = None, folder: Optional[str] = None,
                       name: Optional[str] = None) -> dict:
    """Save a finished episode on this computer and return the file paths. formats: any of "mp3" (default),
    "wav", "srt" (captions). folder defaults to ~/Downloads/MOSS Studio; name defaults to the job id.
    Never overwrites: an existing name gets " (2)" and so on."""
    formats = list(formats or ["mp3"])
    bad = [f for f in formats if f not in ("mp3", "wav", "srt")]
    if bad:
        raise ToolError(f"Unknown format {bad[0]!r}: use mp3, wav or srt.")
    job = await _call("GET", _job_path(job_id))
    if job["status"] != "done":
        raise ToolError(f"Job {job_id} is {job['status']}, not done yet: wait with get_job first.")
    target = Path(folder or os.environ.get("MOSS_STUDIO_SAVE_DIR") or DEFAULT_SAVE_DIR).expanduser()
    target.mkdir(parents=True, exist_ok=True)
    stem = _safe_name(name, job_id)
    saved = []
    for fmt in dict.fromkeys(formats):
        data = await _call("GET", f"{_job_path(job_id)}/episode.{fmt}", raw=True)
        saved.append(str(_write_new(target, stem, fmt, data)))
    return {"saved": saved, "duration": job["episode"]["duration"]}


if __name__ == "__main__":
    server.run()
