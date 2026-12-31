"""Check a script's uncommon words before rendering it: say each one alone, listen, and look for a respelling.

Whisper often guesses the right word from its sentence, so each word is said in a sentence that gives no hint. macOS `say`
is the referee: a word is fine when Whisper mishears that clear voice the same way, or when that voice makes the very same
recording for what was heard (scent, sent). The settings below were measured with an earlier model, Caramel-2.
"""

import json
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from studio_pronunciations import MAX_SAY_CHARS
from studio_words import PAUSE_RE, word_problems

CARRIER = "The next word is {}."
COMMON_FILE = Path(__file__).resolve().parent / "studio_common_words.txt"  # most frequent first
COMMON = 9000  # words this frequent are left alone
SEEDS = (697, 11)  # the second take is for the rarest words, and to confirm a respelling
MAX_TRIES = 8
WORD_RE = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*")
HEARD_RE = re.compile(r"^\W*the next word is\W*", re.IGNORECASE)

_ranks: Dict[str, int] = {}


class CheckBusy(Exception):
    """Another check is still running."""


def macos_say(text: str, path: Path) -> None:
    subprocess.run(["/usr/bin/say", "-v", "Samantha", "-o", str(path), "--data-format=LEI16@24000", text],
                   check=True, timeout=30)


# ----- choosing words ---------------------------------------------------------------------


def _rank(word: str) -> Optional[int]:
    if not _ranks:
        _ranks.update((w, i) for i, w in enumerate(COMMON_FILE.read_text(encoding="utf-8").split()))
    return _ranks.get(word.lower())


def _is_common(word: str) -> bool:
    word = word.lower()
    ranks = [_rank(w) for w in (word, word[:-1] if word.endswith("s") else word)]
    return any(r is not None and r < COMMON for r in ranks)


def uncommon_words(text: str) -> List[str]:
    """Words worth checking, once each, in order. A capital is kept only if every use has one, as in a name."""
    found: Dict[str, str] = {}
    for m in WORD_RE.finditer(PAUSE_RE.sub(" ", text)):
        word = re.sub(r"['’]s$", "", m.group(), flags=re.IGNORECASE)
        if len(word) < 4 or "'" in word or "’" in word or _is_common(word):
            continue
        key = word.lower()
        name = word == word.capitalize() and found.get(key, word) == word
        found[key] = word if name else key
    return list(found.values())


# ----- respelling -------------------------------------------------------------------------

SOUNDS = tuple((re.compile(pattern), say) for pattern, say in (
    (r"^sc(?=[ei])", "sk"), (r"ph", "f"), (r"^c(?=[eiy])", "s"), (r"(?<=[a-z])c(?=[eiy])", "s"), (r"qu", "kw"),
    (r"eigh", "ay"), (r"^kn", "n"), (r"^ps", "s"), (r"^x", "z"), (r"c(?=[aourtl]|$)", "k"), (r"ea(?=[a-z])", "ee"),
    (r"(?<=[a-z])s(?=y$)", "z"), (r"ti(?=on)", "sh"), (r"([b-df-hj-np-tv-z])\1", r"\1"),
))
BETWEEN_VOWELS_RE = re.compile(r"(?<=[aeiouy])[^aeiouy]+(?=[aeiouy])")
TWO_VOWELS_RE = re.compile(r"(?<=[iu])(?=[ao])")
ONE_SOUND = ("ch", "sh", "th", "ph", "ck", "ng")


def _breaks(word: str) -> List[List[int]]:
    """Places where a syllable may end: one group of choices for each run of consonants."""
    groups = []
    for m in BETWEEN_VOWELS_RE.finditer(word):
        start, end = m.span()
        if end == len(word) - 1 and word[end] == "e":  # a silent e
            continue
        inside = [start + 1] if end - start == 2 and m.group() not in ONE_SOUND else \
                 [start, end] if end - start < 3 else [start + 1, start + 2]
        groups.append(inside)
    groups += [[m.start()] for m in TWO_VOWELS_RE.finditer(word)]
    groups = [[i for i in group if 1 < i < len(word) - 1] for group in groups]
    return [group for group in groups if group]


def respellings(word: str) -> List[str]:
    """A few spellings that may help the voice. Guesses: each must be heard before it is worth suggesting."""
    word = word.lower()
    sound = word
    for pattern, say in SOUNDS:
        sound = pattern.sub(say, sound)
    tries = [sound]
    groups = _breaks(word)
    for group in groups:
        tries += [f"{word[:i]}-{word[i:]}" for i in group]
    if len(groups) > 1:
        ends = sorted({group[0] for group in groups})
        tries.insert(2, "-".join(word[a:b] for a, b in zip([0] + ends, ends + [len(word)])))
    if sound != word:
        tries += [f"{sound[:group[0]]}-{sound[group[0]:]}" for group in _breaks(sound)[:2]]
    return [t for t in dict.fromkeys(tries) if t != word][:MAX_TRIES]


# ----- remembering ------------------------------------------------------------------------


class KnownWords:
    """Words the voice got right, kept per voice so a later script doesn't check them again."""

    def __init__(self, path: Optional[Path] = None):
        self._path = path
        self._words: Dict[str, set] = {}
        try:
            data = json.loads(path.read_text(encoding="utf-8")) if path else {}
            self._words = {str(k): {str(w) for w in v} for k, v in data.items()}
        except (OSError, ValueError, AttributeError, TypeError):
            pass  # only a shortcut: without it words are checked again

    def has(self, voice: str, word: str) -> bool:
        return word.lower() in self._words.get(voice, ())

    def add(self, voice: str, word: str) -> None:
        self._words.setdefault(voice, set()).add(word.lower())
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps({k: sorted(v) for k, v in self._words.items()}), encoding="utf-8")
            tmp.replace(self._path)
        except OSError as exc:
            print(f"moss-studio: can't save the checked words: {exc!r}", file=sys.stderr, flush=True)


# ----- checking ---------------------------------------------------------------------------


@dataclass
class _Word:
    n: int
    word: str
    voice: str
    status: str = "queued"  # then checking, and ok, wrong or error
    heard: Optional[str] = None
    suggestion: Optional[str] = None
    tried: List[dict] = field(default_factory=list)
    error: Optional[str] = None
    reference: Optional[Tuple[bytes, str]] = None  # macOS saying it: the recording, and what the listener hears in it
    audio: Dict[str, Path] = field(default_factory=dict)


@dataclass
class _Check:
    id: str
    words: List[_Word]
    folder: Path
    touched: float
    pending: int = 0


class WordChecks:
    def __init__(self, run_on_model: Callable[[Callable[[], None], Callable[[], bool]], None], generate: Callable[..., Path],
                 plan: Callable[..., List[Tuple[str, str]]], listener: Optional[Any], pronunciations: Any,
                 root: Path, reference: Callable[[str, Path], None] = macos_say,
                 known_words: Optional[Path] = None):
        self._run_on_model = run_on_model  # queues a function for the model thread, and whether it still matters
        self._generate = generate          # only call it there
        self._plan = plan                  # script options -> (text, voice) of each line
        self._listener = listener
        self._pronunciations = pronunciations
        self._root = root
        self._say = reference
        self._known = KnownWords(known_words)
        self._checks: Dict[str, _Check] = {}
        self._lock = threading.RLock()

    def create(self, script: str, *, again: bool = False, **options) -> dict:
        """Queue a check of the uncommon words in `script`. `again` also checks words that passed before."""
        if self._listener is None:
            raise ValueError("Checking words needs uv, which runs the listener. Install it and restart Studio.")
        lines = self._plan(script, **options)
        first: Dict[str, str] = {}
        for text, voice in lines:
            for word in uncommon_words(text):
                first.setdefault(word.lower(), voice)
        words = []
        for word in uncommon_words("\n".join(text for text, _ in lines)):
            voice = first[word.lower()]
            if self._pronunciations.apply(word) != word or not again and self._known.has(voice, word):
                continue
            words.append(_Word(len(words) + 1, word, voice))
        with self._lock:
            running = next((c.id for c in self._checks.values() if c.pending), None)
            if running:
                raise CheckBusy(f"Another word check ({running}) is still running. Wait for it or cancel it first.")
            check = _Check(secrets.token_hex(6), words, Path(), time.time(), pending=len(words))
            check.folder = self._root / check.id
            check.folder.mkdir(parents=True)
            self._checks[check.id] = check
            for word in words:
                self._queue(check, word, self._check_word)
            return self._view(check)

    def try_spellings(self, check_id: str, word: str, spellings: Sequence[str]) -> dict:
        """Test your own respellings of a listed word. The first one that works becomes its suggestion."""
        says = [" ".join(str(s).split()) for s in spellings]
        if not 1 <= len(says) <= MAX_TRIES:
            raise ValueError(f"Give 1 to {MAX_TRIES} spellings to try.")
        if not all(re.search(r"[^\W\d_]", s) and len(s) <= MAX_SAY_CHARS and not re.search(r"[<>\[\]]", s) for s in says):
            raise ValueError(f"Each spelling needs letters, no tags, and at most {MAX_SAY_CHARS} characters.")
        with self._lock:
            check = self._checks[check_id]
            found = next((w for w in check.words if w.word.lower() == str(word).strip().lower()), None)
            if found is None:
                raise KeyError(word)
            check.pending += 1
            check.touched = time.time()
            self._queue(check, found, lambda c, w: self._find_respelling(c, w, says, all_of_them=True))
            return self._view(check)

    def get(self, check_id: str) -> Optional[dict]:
        with self._lock:
            check = self._checks.get(check_id)
            return self._view(check) if check else None

    def delete(self, check_id: str) -> None:
        """Forget a check. Its queued words are skipped."""
        with self._lock:
            check = self._checks.pop(check_id)
        shutil.rmtree(check.folder, ignore_errors=True)

    def audio(self, check_id: str, n: int, which: str) -> Optional[Path]:
        with self._lock:
            check = self._checks.get(check_id)
            if check is None or not 1 <= n <= len(check.words):
                return None
            path = check.words[n - 1].audio.get(which)
            return path if path and path.is_file() else None

    def forget_old(self, before: float) -> None:
        with self._lock:
            old = [c.id for c in self._checks.values() if c.touched < before and not c.pending]
        for check_id in old:
            self.delete(check_id)

    # ----- on the model thread --------------------------------------------------------------

    def _queue(self, check: _Check, word: _Word, work: Callable[[_Check, _Word], None]) -> None:
        def run() -> None:
            try:
                if self._alive(check):
                    work(check, word)
            except Exception as exc:
                if self._alive(check):  # a deleted check loses its folder, so a write fails
                    print(f"moss-studio: checking '{word.word}': {exc!r}", file=sys.stderr, flush=True)
                word.status, word.error = "error", str(exc) or exc.__class__.__name__
            finally:
                with self._lock:
                    check.pending -= 1
                    check.touched = time.time()
                if not self._alive(check):
                    shutil.rmtree(check.folder, ignore_errors=True)  # the engine makes it again
        self._run_on_model(run, lambda: self._alive(check))

    def _alive(self, check: _Check) -> bool:
        return self._checks.get(check.id) is check

    def _check_word(self, check: _Check, word: _Word) -> None:
        word.status = "checking"
        for seed in SEEDS if _rank(word.word) is None else SEEDS[:1]:
            path, heard, ok = self._hear(check, word, word.word, seed)
            if not ok:
                word.heard = heard
                self._keep(word, "wrong", path)
                self._find_respelling(check, word, respellings(word.word))
                word.status = "wrong"
                return
            path.unlink(missing_ok=True)
        word.status = "ok"
        self._known.add(word.voice, word.word)

    def _find_respelling(self, check: _Check, word: _Word, says: Sequence[str], all_of_them: bool = False) -> None:
        found = None
        for say in says:
            for seed in SEEDS:
                if not self._alive(check):
                    return
                path, heard, ok = self._hear(check, word, say, seed)
                if ok and seed == SEEDS[-1] and not found:
                    found = say
                    self._keep(word, "suggestion", path)
                else:
                    path.unlink(missing_ok=True)
                if not ok:
                    break
            word.tried.append({"say": say, "heard": heard, "ok": ok})
            if found and not all_of_them:
                break
        if found:
            word.suggestion = found

    def _hear(self, check: _Check, word: _Word, say: str, seed: int) -> Tuple[Path, str, bool]:
        path = Path(self._generate(CARRIER.format(say), voice=word.voice, seed=seed,
                                   output=check.folder / f"{word.n:04d}-{secrets.token_hex(4)}.wav"))
        heard = self._listen(path)
        what = HEARD_RE.sub("", heard).strip(" .!?,")
        ok = not word_problems(CARRIER.format(word.word), heard) or self._sounds_right(check, word, heard, what)
        return path, what, ok

    def _sounds_right(self, check: _Check, word: _Word, heard: str, what: str) -> bool:
        """Whether the referee takes `heard` for the word too. Without a referee, go by the script alone."""
        path = check.folder / f"reference-{word.n:04d}.wav"
        try:
            if word.reference is None:
                sound = self._reference_sound(word.word, path)
                word.reference = sound, self._listener.hear(path) or ""
            sound, reference_heard = word.reference
            return (bool(reference_heard) and not word_problems(reference_heard, heard)
                    or bool(what) and self._reference_sound(what, path) == sound)
        except Exception as exc:
            print(f"moss-studio: no reference for '{word.word}': {exc!r}", file=sys.stderr, flush=True)
            return False
        finally:
            path.unlink(missing_ok=True)

    def _reference_sound(self, words: str, path: Path) -> bytes:
        self._say(CARRIER.format(words), path)
        return path.read_bytes()

    def _listen(self, path: Path) -> str:
        heard = self._listener.hear(path)
        if heard is None:
            raise RuntimeError("Couldn't listen to this word. Try again in a few minutes.")
        return heard

    @staticmethod
    def _keep(word: _Word, which: str, path: Path) -> None:
        old = word.audio.get(which)
        word.audio[which] = path
        if old:
            old.unlink(missing_ok=True)

    def _view(self, check: _Check) -> dict:
        """The check, with only the words that need attention."""
        return {
            "id": check.id,
            "status": "checking" if check.pending else "done",
            "progress": {"done": sum(w.status in ("ok", "wrong", "error") for w in check.words),
                         "total": len(check.words)},
            "words": [{"n": w.n, "word": w.word, "voice": w.voice, "status": w.status,
                       "heard": w.heard, "suggestion": w.suggestion, "tried": list(w.tried), "error": w.error,
                       **{f"{which}_url": f"/api/checks/{check.id}/words/{w.n}/{which}.wav" if which in w.audio else None
                          for which in ("wrong", "suggestion")}}
                      for w in check.words if w.status in ("wrong", "error")],
        }
