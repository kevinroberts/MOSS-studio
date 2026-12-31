"""MOSS Studio jobs: one model thread renders lines in order and joins them into episodes."""

import gc
import os
import queue
import random
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from studio_captions import build_srt, caption_cues
from studio_checks import WordChecks, macos_say
from studio_pronunciations import Pronunciations
from studio_script import Script, default_voices, parse_script, refuse_tone_tags, runaway_limit
from studio_sounds import Span, silenced, stray_candidates
from studio_turns import CARAMEL
from studio_words import Problem, badness, describe_problems, same_words, word_problems

SAMPLE_RATE = 24000
FIRST_SEED = 697
DIALOG_GAP_MS = 350
NARRATION_GAP_MS = 300
PARAGRAPH_GAP_MS = 700
MAX_GAP_MS = 3000
MAX_TAKES = 4
MAX_LINE_CHARS = 2000
MAX_PENDING_LINES = 600  # two full-length scripts; past that a new job waits far too long
TITLE_CHARS = 60
RUNAWAY_WARNING = ("Every take of this line ran far too long and may be glitched. "
                   "Try a retake, or give the line a few more words.")
WORDS_WARNING = "The words may be wrong: {}. Listen to it, then retake or edit the line if they are."
STRAY_WARNING = "There may be a stray sound at {}, such as an “um” or a false start. Listen to it, then retake the line if so."
STRAY_BADNESS = 10  # as bad as a wrong word of ten letters


class QueueFull(Exception):
    """Too many lines are already waiting for the model."""


def join_clips(clips: List[np.ndarray], gaps_ms: List[int], sr: int = SAMPLE_RATE) -> np.ndarray:
    if len(gaps_ms) != max(len(clips) - 1, 0):
        raise ValueError("Need exactly one gap between each pair of clips.")
    parts: List[np.ndarray] = []
    for i, clip in enumerate(clips):
        if i:
            parts.append(np.zeros(int(sr * gaps_ms[i - 1] / 1000), dtype=np.float32))
        parts.append(np.asarray(clip, dtype=np.float32).reshape(-1))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


def gaps_for(script: Script, gap_ms: Optional[int]) -> List[int]:
    if script.mode == "dialog":
        return [DIALOG_GAP_MS if gap_ms is None else gap_ms] * (len(script.lines) - 1)
    base, para = (NARRATION_GAP_MS, PARAGRAPH_GAP_MS) if gap_ms is None else (gap_ms, gap_ms * 2)
    return [para if cur.paragraph != prev.paragraph else base
            for prev, cur in zip(script.lines, script.lines[1:])]


@dataclass
class _Line:
    n: int
    speaker: Optional[str]
    voice: str
    text: str
    status: str = "queued"
    seed: int = FIRST_SEED
    duration: Optional[float] = None
    error: Optional[str] = None
    warning: Optional[str] = None
    checked: bool = False  # a listener compared this take with the script
    path: Optional[Path] = None
    spoken: Optional[str] = None  # what the model read, when the pronunciation list changed it
    version: int = 0  # bumped by retake/edit so a take already in flight is thrown away


@dataclass
class _Take:
    seed: int
    path: Path
    duration: float
    runaway: bool
    problems: Optional[List[Problem]]  # None: nobody listened to it
    strays: List[Span] = field(default_factory=list)

    def rank(self) -> tuple:
        return self.runaway, badness(self.problems or []) + STRAY_BADNESS * len(self.strays), self.duration

    def warning(self) -> Optional[str]:
        if self.runaway:
            return RUNAWAY_WARNING
        parts = []
        if self.problems:
            parts.append(WORDS_WARNING.format(describe_problems(self.problems)))
        if self.strays:
            parts.append(STRAY_WARNING.format(self.stray_times()))
        return " ".join(parts) or None

    def stray_times(self) -> str:
        return " and ".join(f"{start:.1f} s" for start, _ in self.strays)


@dataclass
class _Job:
    id: str
    mode: str
    gaps: List[int]
    lines: List[_Line]
    created: float
    touched: float
    episode_duration: Optional[float] = None
    error: Optional[str] = None
    folder: Path = field(default=None)
    episode_version: int = 0  # bumped whenever the episode is rebuilt or thrown away

    @property
    def wav(self) -> Path:
        return self.folder / "episode.wav"

    @property
    def mp3(self) -> Path:
        return self.folder / "episode.mp3"


class Studio:
    DEFAULT_FFMPEG = str(Path.home() / ".local/bin/ffmpeg")

    def __init__(self, engine_factory: Callable[[], Any], root: Path,
                 voices: Callable[[], Sequence[str]], idle_unload_s: float = 600, ttl_s: float = 86400,
                 use_caffeinate: bool = True, ffmpeg: Optional[str] = None,
                 max_pending_lines: int = MAX_PENDING_LINES, listener: Optional[Any] = None,
                 pronunciations: Optional[Pronunciations] = None,
                 reference: Callable[[str, Path], None] = macos_say, known_words: Optional[Path] = None,
                 busy_elsewhere: Callable[[], bool] = lambda: False, turn_poll_s: float = 5):
        self.engine_factory = engine_factory
        self.listener = listener  # hear(path) -> words or None, and close(); None turns the word check off
        self.pronunciations = pronunciations or Pronunciations()
        self.root = Path(root)
        self._voices = voices  # asked every time: clips come and go while Studio runs
        self.busy_elsewhere = busy_elsewhere  # True while Caramel Studio needs the memory
        self.turn_poll_s = turn_poll_s
        self.waiting_for: Optional[str] = None
        self._stopping = threading.Event()
        self.idle_unload_s = idle_unload_s
        self.ttl_s = ttl_s
        self.use_caffeinate = use_caffeinate
        self.max_pending_lines = max_pending_lines
        self.ffmpeg = ffmpeg or shutil.which("ffmpeg") or self.DEFAULT_FFMPEG
        self._jobs: Dict[str, _Job] = {}
        self._lock = threading.RLock()
        self._mp3_lock = threading.Lock()
        self._queue: "queue.Queue[Any]" = queue.Queue()  # (work, whether it still matters), or None to stop
        self._pending = 0
        self._engine = None
        self._caffeinate: Optional[subprocess.Popen] = None
        # Jobs don't survive a restart, so their old files are just litter.
        if self.root.exists():
            for child in self.root.iterdir():
                if child.is_dir():
                    shutil.rmtree(child, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.checks = WordChecks(self._run_on_model, self._generate, self._spoken_lines, listener, self.pronunciations,
                                 self.root, reference, known_words)
        self._worker = threading.Thread(target=self._run, name="moss-model", daemon=True)
        self._worker.start()

    # ----- public API -------------------------------------------------------------------

    @property
    def model_loaded(self) -> bool:
        return self._engine is not None

    @property
    def voices(self) -> Tuple[str, ...]:
        return tuple(self._voices())

    def _plan(self, script: str, mode: str, voices: Optional[Dict[str, str]], voice: Optional[str]) -> tuple:
        """Parse and assign voices exactly as a render would. Returns (parsed script, speaker→voice, narrator)."""
        parsed = parse_script(script, mode=mode)
        known = self.voices
        if not known:
            raise ValueError("There are no voices. Put a short WAV of someone speaking in the voices folder.")
        mapping = default_voices(parsed.speakers, known)
        for name, v in (voices or {}).items():
            if v not in known:
                raise ValueError(f"Unknown voice '{v}' for {name}. Use one of: {', '.join(known)}.")
            if name in mapping:
                mapping[name] = v
        narrator = voice or known[0]
        if narrator not in known:
            raise ValueError(f"Unknown voice '{narrator}'. Use one of: {', '.join(known)}.")
        return parsed, mapping, narrator

    def preview(self, script: str, *, mode: str = "auto", voices: Optional[Dict[str, str]] = None,
                voice: Optional[str] = None) -> dict:
        """What a render of `script` would speak, line by line, without rendering anything."""
        parsed, mapping, narrator = self._plan(script, mode, voices, voice)
        return {
            "mode": parsed.mode,
            "speakers": [{"name": n, "voice": mapping[n]} for n in parsed.speakers],
            "lines": [{"n": l.n, "speaker": l.speaker, "voice": mapping[l.speaker] if l.speaker else narrator,
                       "text": l.text, "spoken": self._respelled(l.text),
                       "paragraph": l.paragraph} for l in parsed.lines],
        }

    def _spoken_lines(self, script: str, *, mode: str = "auto", voices: Optional[Dict[str, str]] = None,
                      voice: Optional[str] = None) -> List[tuple]:
        parsed, mapping, narrator = self._plan(script, mode, voices, voice)
        return [(l.text, mapping[l.speaker] if l.speaker else narrator) for l in parsed.lines]

    def create_job(self, script: str, *, mode: str = "auto", voices: Optional[Dict[str, str]] = None,
                   voice: Optional[str] = None,
                   gap_ms: Optional[int] = None) -> dict:
        if gap_ms is not None:
            gap_ms = int(gap_ms)
            if not 0 <= gap_ms <= MAX_GAP_MS:
                raise ValueError(f"gap_ms must be between 0 and {MAX_GAP_MS}.")
        parsed, mapping, narrator = self._plan(script, mode, voices, voice)
        now = time.time()
        job = _Job(
            id=secrets.token_hex(6), mode=parsed.mode, gaps=gaps_for(parsed, gap_ms),
            lines=[_Line(l.n, l.speaker, mapping[l.speaker] if l.speaker else narrator, l.text)
                   for l in parsed.lines],
            created=now, touched=now,
        )
        job.folder = self.root / job.id
        with self._lock:
            waiting = self._unfinished_lines()
            if waiting + len(job.lines) > self.max_pending_lines:
                raise QueueFull(
                    f"The queue already has {waiting} lines waiting and this script adds {len(job.lines)} lines; "
                    f"the limit is {self.max_pending_lines}. Cancel a job or try again later.")
            job.folder.mkdir(parents=True)
            self._jobs[job.id] = job
            for line in job.lines:
                self._enqueue(job.id, line.n)
            return self._view(job)

    def get_job(self, job_id: str) -> Optional[dict]:
        with self._lock:
            job = self._jobs.get(job_id)
            return self._view(job) if job else None

    def list_jobs(self) -> List[dict]:
        """Every job still kept, newest first, without its lines."""
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created, reverse=True)
            out = []
            for job in jobs:
                v = self._view(job)
                first = job.lines[0] if job.lines else None
                title = "" if first is None else (f"{first.speaker}: {first.text}" if first.speaker else first.text)
                if len(title) > TITLE_CHARS:
                    title = title[:TITLE_CHARS - 1].rstrip() + "…"
                out.append({"id": job.id, "mode": job.mode, "status": v["status"],
                            "created": job.created, "touched": job.touched, "progress": v["progress"],
                            "title": title, "episode_duration": job.episode_duration, "error": job.error})
            return out

    def delete_job(self, job_id: str) -> None:
        """Forget a job and its files. Its queued lines are skipped; a take in flight is thrown away."""
        with self._lock:
            job = self._jobs.pop(job_id, None)
        if job is None:
            raise KeyError(job_id)
        shutil.rmtree(job.folder, ignore_errors=True)

    def set_gap(self, job_id: str, n: int, ms: int) -> dict:
        """Set the pause after line n. Only re-joins the episode: no line is rendered again."""
        ms = int(ms)
        if not 0 <= ms <= MAX_GAP_MS:
            raise ValueError(f"The pause must be between 0 and {MAX_GAP_MS} ms.")
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if not 1 <= n <= len(job.gaps):
                raise IndexError(n)
            job.gaps[n - 1] = ms
            job.touched = time.time()
            if job.episode_duration is not None:
                try:
                    self._build_episode(job)
                except Exception as exc:
                    print(f"moss-studio: job {job_id} episode re-join failed: {exc!r}", file=sys.stderr, flush=True)
                    self._invalidate(job)
                    job.error = f"Couldn't join the episode: {exc}"
            return self._view(job)

    def retake(self, job_id: str, n: int) -> dict:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if not 1 <= n <= len(job.lines):
                raise IndexError(n)
            line = job.lines[n - 1]
            # A queued line will render soon anyway. A rendering one gets a new seed, so the
            # take in flight is thrown away when it lands and the new one renders after it.
            if line.status != "queued":
                line.seed = random.randint(1, 2**31 - 1)
                self._requeue(job, line)
            return self._view(job)

    def edit_line(self, job_id: str, n: int, *, text: str) -> dict:
        text = " ".join(str(text).split())
        if not text:
            raise ValueError("The line can't be empty.")
        if len(text) > MAX_LINE_CHARS:
            raise ValueError(f"A line can be at most {MAX_LINE_CHARS:,} characters.")
        refuse_tone_tags(text)
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise KeyError(job_id)
            if not 1 <= n <= len(job.lines):
                raise IndexError(n)
            line = job.lines[n - 1]
            line.text = text
            job.touched = time.time()
            # A queued line picks up the new words when it starts; anything else renders again.
            if line.status != "queued":
                self._requeue(job, line)
            return self._view(job)

    def status(self) -> dict:
        """What the menu-bar app shows: model state, queue depth and the job being worked on."""
        with self._lock:
            busy = [j for j in self._jobs.values()
                    if any(l.status in ("queued", "rendering") for l in j.lines)]
            first = min(busy, key=lambda j: j.created) if busy else None
            active = None if first is None else {
                "job": first.id, "mode": first.mode,
                "done": sum(l.status == "done" for l in first.lines), "total": len(first.lines)}
            return {"model_loaded": self.model_loaded, "pending_lines": self._pending, "active": active,
                    "waiting_for": self.waiting_for}

    def captions(self, job_id: str) -> Optional[str]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.episode_duration is None:
                return None
            rows = [(l.speaker if job.mode == "dialog" else None, l.text, l.duration) for l in job.lines]
            return build_srt(caption_cues(rows, job.gaps))

    def line_path(self, job_id: str, n: int) -> Optional[Path]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or not 1 <= n <= len(job.lines):
                return None
            p = job.lines[n - 1].path
            return p if p and p.is_file() else None

    def episode_path(self, job_id: str, fmt: str) -> Optional[Path]:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.episode_duration is None or not job.wav.is_file():
                return None
            if fmt == "wav":
                return job.wav
            if fmt != "mp3":
                return None
            wav, mp3, version = job.wav, job.mp3, job.episode_version
        with self._mp3_lock:
            if not mp3.is_file():
                tmp = mp3.with_suffix(".tmp.mp3")
                subprocess.run([self.ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(wav),
                                "-codec:a", "libmp3lame", "-b:a", "160k", str(tmp)], check=True)
                with self._lock:
                    if (self._jobs.get(job_id) is not job or job.episode_duration is None
                            or job.episode_version != version):  # the episode changed mid-encode
                        tmp.unlink(missing_ok=True)
                        return None
                    tmp.replace(mp3)
            return mp3

    def cleanup(self, now: Optional[float] = None) -> None:
        now = time.time() if now is None else now
        with self._lock:
            old = [j for j in self._jobs.values() if now - j.touched > self.ttl_s]
            for job in old:
                del self._jobs[job.id]
        for job in old:
            shutil.rmtree(job.folder, ignore_errors=True)
        self.checks.forget_old(now - self.ttl_s)

    def shutdown(self) -> None:
        self._stopping.set()
        self._queue.put(None)
        self._worker.join(timeout=10)
        if self.listener is not None:
            self.listener.close()
        self._stop_caffeinate()

    # ----- internals --------------------------------------------------------------------

    def _respelled(self, text: str) -> Optional[str]:
        """The text with the pronunciation list applied, or None if that changes nothing."""
        spoken = self.pronunciations.apply(text)
        return None if spoken == text else spoken

    def _unfinished_lines(self) -> int:
        return sum(l.status in ("queued", "rendering") for j in self._jobs.values() for l in j.lines)

    def _enqueue(self, job_id: str, n: int) -> None:
        self._run_on_model(lambda: self._render(job_id, n), lambda: job_id in self._jobs)

    def _run_on_model(self, work: Callable[[], None], wanted: Callable[[], bool]) -> None:
        with self._lock:
            self._pending += 1
            self._start_caffeinate()
        self._queue.put((work, wanted))

    def _generate(self, text: str, **options) -> Path:
        """One take from the model. Only for the model thread."""
        return Path(self._loaded_engine().generate(text, **options)[0])

    def _loaded_engine(self) -> Any:
        if self._engine is None:
            self._engine = self.engine_factory()
        return self._engine

    def _requeue(self, job: _Job, line: _Line) -> None:
        line.version += 1
        line.status, line.error, line.warning, line.checked, line.spoken = "queued", None, None, False, None
        job.touched = time.time()
        self._invalidate(job)
        self._enqueue(job.id, line.n)

    def _invalidate(self, job: _Job) -> None:
        job.episode_version += 1
        job.episode_duration = None
        job.error = None
        job.wav.unlink(missing_ok=True)
        job.mp3.unlink(missing_ok=True)

    def _view(self, job: _Job) -> dict:
        states = [l.status for l in job.lines]
        if any(s in ("queued", "rendering") for s in states):
            status = "queued" if all(s == "queued" for s in states) else "rendering"
        elif "error" in states or job.error:
            status = "error"
        else:
            status = "done" if job.episode_duration is not None else "rendering"
        base = f"/api/jobs/{job.id}"
        return {
            "id": job.id, "mode": job.mode, "status": status, "error": job.error,
            "created": job.created,
            "waiting_for": self.waiting_for if status in ("queued", "rendering") else None,
            "progress": {"done": states.count("done"), "total": len(states)},
            "lines": [{"n": l.n, "speaker": l.speaker, "voice": l.voice, "text": l.text,
                       "spoken": l.spoken, "status": l.status, "duration": l.duration, "seed": l.seed, "error": l.error,
                       "warning": l.warning, "checked": l.checked,
                       "gap_after_ms": job.gaps[l.n - 1] if l.n <= len(job.gaps) else None,
                       "url": f"{base}/lines/{l.n}.wav" if l.status == "done" else None}
                      for l in job.lines],
            "episode": None if job.episode_duration is None else {
                "duration": job.episode_duration, "wav": f"{base}/episode.wav", "mp3": f"{base}/episode.mp3",
                "srt": f"{base}/episode.srt"},
        }

    def _run(self) -> None:
        last_work = time.time()
        last_cleanup = time.time()
        tick = max(0.05, min(1.0, self.idle_unload_s / 4))
        while True:
            try:
                item = self._queue.get(timeout=tick)
            except queue.Empty:
                now = time.time()
                if self._engine is not None and now - last_work > self.idle_unload_s:
                    self._unload()
                if now - last_cleanup > 600:
                    self.cleanup(now)
                    last_cleanup = now
                continue
            if item is None:
                return
            work, wanted = item
            try:
                self._wait_for_turn(wanted)
                if self._stopping.is_set():
                    return
                work()
            except Exception as exc:  # never let the model thread die
                print(f"moss-studio: unexpected error: {exc!r}", file=sys.stderr, flush=True)
            finally:
                last_work = time.time()
                with self._lock:
                    self._pending -= 1
                    if self._pending == 0:
                        self._stop_caffeinate()

    def _wait_for_turn(self, wanted: Callable[[], bool]) -> None:
        """Hold the next piece of work while Caramel Studio renders, with our model out of its way."""
        while wanted() and not self._stopping.is_set() and self.busy_elsewhere():
            if self.waiting_for is None:
                self.waiting_for = CARAMEL
                print(f"moss-studio: waiting for {CARAMEL} to finish", flush=True)
                if self._engine is not None:
                    self._unload()
            self._stopping.wait(self.turn_poll_s)
        self.waiting_for = None

    def _render(self, job_id: str, n: int) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            line = job.lines[n - 1]
            if line.status != "queued":
                return
            line.status = "rendering"
            text, voice, seed, version = line.text, line.voice, line.seed, line.version
            folder = job.folder
        spoken = self._respelled(text)
        limit = runaway_limit(spoken or text)
        takes: List[_Take] = []
        error = None
        try:
            engine = self._loaded_engine()
            take_seed = seed
            for _ in range(MAX_TAKES):
                path, duration, _ = engine.generate(
                    spoken or text, voice=voice, seed=take_seed,
                    output=folder / f"line-{n:03d}-{take_seed}.wav")
                runaway = duration > limit
                problems, strays = (None, []) if runaway else self._listen(text, Path(path))
                take = _Take(take_seed, Path(path), duration, runaway, problems, strays)
                babble = any(not expected for expected, _ in problems or [])  # extra words: a new take may stop in time
                heard_before = not babble and any(t.problems == take.problems for t in takes)
                takes.append(take)
                if not runaway and not strays and (not problems or heard_before):
                    break  # fine, or misheard the same way twice: likely a word the listener doesn't know
                why = (f"ran {duration:.1f}s (limit {limit:.1f}s)" if runaway else
                       "; ".join(filter(None, [describe_problems(problems or []),
                                               strays and f"stray sound at {take.stray_times()}"])))
                print(f"moss-studio: job {job_id} line {n}: take {len(takes)}: {why}", flush=True)
                take_seed = random.randint(1, 2**31 - 1)
        except Exception as exc:
            with self._lock:
                deleted = self._jobs.get(job_id) is not job  # its folder went with it, so the write failed
            if not deleted:
                print(f"moss-studio: job {job_id} line {n}: {exc!r}", file=sys.stderr, flush=True)
            error = str(exc) or exc.__class__.__name__
        best = min(takes, key=_Take.rank) if takes and not error else None
        for take in takes:
            if best is None or take.path != best.path:
                take.path.unlink(missing_ok=True)
        with self._lock:
            if self._jobs.get(job_id) is not job:  # deleted mid-render: the engine made its folder again
                shutil.rmtree(folder, ignore_errors=True)
                return
            if line.version != version:  # retaken or edited mid-render
                if best:
                    best.path.unlink(missing_ok=True)
                return
            old = line.path
            if error:
                line.status, line.error = "error", error
            else:
                line.status, line.error, line.path, line.duration = "done", None, best.path, best.duration
                line.seed, line.checked, line.spoken = best.seed, best.problems is not None, spoken
                line.warning = best.warning()
                if old and old != line.path:
                    old.unlink(missing_ok=True)
            if all(l.status == "done" for l in job.lines):
                try:
                    self._build_episode(job)
                except Exception as exc:
                    print(f"moss-studio: job {job_id} episode join failed: {exc!r}", file=sys.stderr, flush=True)
                    job.error = f"Couldn't join the episode: {exc}"

    def _listen(self, text: str, path: Path) -> Tuple[Optional[List[Problem]], List[Span]]:
        """Words that are wrong in a take (None if there is no listener or it can't say) and sounds that are no word."""
        if self.listener is None:
            return None, []
        problems = None
        try:
            heard = self.listener.hear(path)
            if heard is not None:
                problems = word_problems(text, heard)
                return problems, self._stray_sounds(text, heard, path)
        except Exception as exc:  # the check is a bonus: never lose a take over it
            print(f"moss-studio: word check failed: {exc!r}", file=sys.stderr, flush=True)
        return problems, []

    def _stray_sounds(self, text: str, heard: str, path: Path) -> List[Span]:
        words = getattr(heard, "words", ())
        audio, sr = sf.read(str(path), dtype="float32")
        quiet = path.with_name(f"{path.stem}-quiet.wav")
        found = []
        try:
            for span in stray_candidates(audio, sr, words, text):
                sf.write(str(quiet), silenced(audio, sr, span), sr)
                again = self.listener.hear(quiet)
                if again is not None and same_words(heard, again):
                    found.append(span)
        finally:
            quiet.unlink(missing_ok=True)
        return found

    def _build_episode(self, job: _Job) -> None:
        clips = [sf.read(str(l.path), dtype="float32")[0] for l in job.lines]
        audio = join_clips(clips, job.gaps, SAMPLE_RATE)
        tmp = job.folder / "episode.tmp.wav"
        sf.write(str(tmp), audio, SAMPLE_RATE, subtype="PCM_24")
        tmp.replace(job.wav)
        job.episode_version += 1
        job.mp3.unlink(missing_ok=True)
        job.episode_duration = len(audio) / SAMPLE_RATE

    def _unload(self) -> None:
        if self.listener is not None:
            self.listener.close()
        self._engine = None
        gc.collect()
        mx = sys.modules.get("mlx.core")
        if mx is not None and hasattr(mx, "clear_cache"):
            mx.clear_cache()
        print("moss-studio: model unloaded", flush=True)

    def _start_caffeinate(self) -> None:
        if self.use_caffeinate and self._caffeinate is None:
            try:
                self._caffeinate = subprocess.Popen(["/usr/bin/caffeinate", "-i", "-w", str(os.getpid())])
            except OSError:
                self._caffeinate = None

    def _stop_caffeinate(self) -> None:
        if self._caffeinate is not None:
            self._caffeinate.terminate()
            self._caffeinate = None
