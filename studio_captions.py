"""SRT captions for a MOSS Studio episode, timed from each clip's length and the gaps between them."""

import math
import re
import textwrap
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

ROW_CHARS = 42      # common subtitle guidance: two rows of about 42 characters
MAX_ROWS = 2
MAX_CUE_SECONDS = 7.0

PAUSE_RE = re.compile(r"<p:\d+>")
SENTENCE_END_RE = re.compile(r"(?<=[.!?…])\s+")


@dataclass
class Cue:
    start: float
    end: float
    text: str


def clean_caption(text: str) -> str:
    return " ".join(PAUSE_RE.sub(" ", text).split())


def _rows(text: str) -> List[str]:
    return textwrap.wrap(text, ROW_CHARS, break_on_hyphens=False) or [""]


def _fits(text: str) -> bool:
    return len(_rows(text)) <= MAX_ROWS


def _pieces(text: str, prefix: str) -> List[str]:
    """Pack whole sentences into two-row cues where they fit; fall back to words."""
    pieces: List[str] = []
    cur = ""

    def lead():
        return prefix if not pieces else ""

    for sentence in SENTENCE_END_RE.split(text):
        trial = f"{cur} {sentence}".strip()
        if _fits(lead() + trial):
            cur = trial
            continue
        if cur:
            pieces.append(cur)
            cur = ""
        if _fits(lead() + sentence):
            cur = sentence
            continue
        for word in sentence.split():
            trial = f"{cur} {word}".strip()
            if cur and not _fits(lead() + trial):
                pieces.append(cur)
                cur = word
            else:
                cur = trial
    if cur:
        pieces.append(cur)
    return pieces


def _split_evenly(piece: str, parts: int) -> List[str]:
    words = piece.split()
    size = math.ceil(len(words) / parts)
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)]


def caption_cues(lines: Sequence[Tuple[Optional[str], str, float]], gaps_ms: Sequence[int]) -> List[Cue]:
    """`lines` are (speaker or None, text, clip seconds); `gaps_ms` sit between consecutive clips."""
    if len(gaps_ms) != max(len(lines) - 1, 0):
        raise ValueError("Need exactly one gap between each pair of lines.")
    cues: List[Cue] = []
    t = 0.0
    for i, (speaker, raw, duration) in enumerate(lines):
        if i:
            t += gaps_ms[i - 1] / 1000
        text = clean_caption(raw)
        if text:
            prefix = f"{speaker}: " if speaker else ""
            pieces = _pieces(text, prefix)
            total = sum(len(p.split()) for p in pieces)
            # Pieces still longer than MAX_CUE_SECONDS are cut evenly by words.
            timed: List[Tuple[str, float]] = []
            for p in pieces:
                share = duration * len(p.split()) / total
                parts = max(1, math.ceil(share / MAX_CUE_SECONDS - 1e-9))
                subs = _split_evenly(p, parts) if parts > 1 else [p]
                n_words = len(p.split())
                timed += [(s, share * len(s.split()) / n_words) for s in subs]
            start = t
            for j, (p, secs) in enumerate(timed):
                end = t + duration if j == len(timed) - 1 else start + secs
                body = (prefix if j == 0 else "") + p
                cues.append(Cue(round(start, 3), round(end, 3), "\n".join(_rows(body))))
                start = end
        t += duration
    return cues


def _stamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(cues: Sequence[Cue]) -> str:
    return "".join(f"{i}\n{_stamp(c.start)} --> {_stamp(c.end)}\n{c.text}\n\n"
                   for i, c in enumerate(cues, start=1))
