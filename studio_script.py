"""Turn a pasted script into lines for MOSS Studio: a dialog or narration."""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

MAX_CHARS = 20_000
MAX_LINES = 300
MAX_SENTENCES = 3
MAX_WORDS = 40
CLIPPED_WORDS = 3  # "Reliable. Dependable.": sentences this short belong with the one before
CLIPPED_SLACK = 10  # so they may take a line this many words past MAX_WORDS
MODES = ("auto", "dialog", "narration")

# A name starts with a letter (any script). The page previews via /api/parse, so this is the only copy.
SPEAKER_RE = re.compile(r"^\s*([^\W\d_][\w .'-]{0,30}?)\s*(?:\[(\w+)\])?\s*:\s*(.+)$")
SENTENCE_END_RE = re.compile(r"(?:(?<=[.!?…])|(?<=[.!?…][\"'”’)]))\s+")
PAUSE_RE = re.compile(r"<p:(\d+)>")
TAG_RE = re.compile(r"^\s*(\[\w+\])")  # at the start of a paragraph
TONE_RE = re.compile(r"\[(?:normal|thinking|happy|excited|serious|shout)\]", re.IGNORECASE)  # what Caramel Studio takes


class ScriptError(ValueError):
    pass


@dataclass
class Line:
    n: int
    speaker: Optional[str]
    text: str
    paragraph: int = 0


@dataclass
class Script:
    mode: str
    lines: List[Line]
    speakers: List[str] = field(default_factory=list)


def runaway_limit(text: str) -> float:
    """Longest believable take for `text`, in seconds.

    MOSS sometimes misses its moment to stop, mostly on lines of a few words, and repeats itself or babbles. It speaks
    at 0.3 to 0.5 s a word and makes pauses up to a fifth longer than asked.
    """
    pauses = sum(int(ms) for ms in PAUSE_RE.findall(text)) / 1000
    words = len(PAUSE_RE.sub(" ", text).split())
    return 1.5 + 0.75 * words + 1.5 * pauses


def refuse_tone_tags(text: str) -> None:
    """Caramel Studio's tone tags would be read aloud, so say they don't work here."""
    m = TONE_RE.search(text)
    if m:
        raise ScriptError(_no_tones(m.group()))


def _no_tones(tag: str) -> str:
    return f"MOSS Studio has no tones, so '{tag}' would be read aloud. Remove the tag."


def _refuse_tags(raw: List[str], dialog: bool) -> None:
    """Tone tags anywhere, and any other one-word tag where a tone would go."""
    starts = True  # of a paragraph
    for i, row in enumerate(raw, start=1):
        speaker = SPEAKER_RE.match(row)
        tag = TONE_RE.search(row) or (starts and not dialog and TAG_RE.match(row))
        found = f"[{speaker.group(2)}]" if dialog and speaker and speaker.group(2) else tag and tag.group().strip()
        if found:
            raise ScriptError(f"Line {i}: {_no_tones(found)}")
        starts = not row.strip()


def parse_script(text: str, mode: str = "auto") -> Script:
    if mode not in MODES:
        raise ScriptError(f"mode must be one of {', '.join(MODES)}.")
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    if len(text) > MAX_CHARS:
        raise ScriptError(f"The script is {len(text):,} characters; the limit is {MAX_CHARS:,}.")
    raw = text.split("\n")
    first = next((r for r in raw if r.strip()), None)
    if first is None:
        raise ScriptError("The script is empty.")
    if mode == "auto":
        mode = "dialog" if _looks_like_dialog([r for r in raw if r.strip()]) else "narration"
    _refuse_tags(raw, dialog=mode == "dialog")
    script = _dialog(raw) if mode == "dialog" else _narration(text)
    if len(script.lines) > MAX_LINES:
        raise ScriptError(f"The script makes {len(script.lines)} lines; the limit is {MAX_LINES}.")
    return script


def _looks_like_dialog(rows: List[str]) -> bool:
    """Auto mode: dialog only when every line is `Name: text` and no name has a digit ("Step 1:")."""
    matches = [SPEAKER_RE.match(r) for r in rows]
    return all(matches) and not any(re.search(r"\d", m.group(1)) for m in matches)


def _dialog(raw: List[str]) -> Script:
    lines: List[Line] = []
    speakers: List[str] = []
    for i, row in enumerate(raw, start=1):
        if not row.strip():
            continue
        m = SPEAKER_RE.match(row)
        if m:
            name, body = m.group(1).strip(), m.group(3).strip()
            if name not in speakers:
                speakers.append(name)
            lines.append(Line(n=len(lines) + 1, speaker=name, text=body))
        elif lines:
            lines[-1].text = f"{lines[-1].text} {row.strip()}"
        else:
            raise ScriptError(f"Line {i} has no speaker. Start dialog lines with 'Name:'.")
    return Script(mode="dialog", lines=lines, speakers=speakers)


def _narration(text: str) -> Script:
    lines: List[Line] = []
    paragraphs = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    for pi, para in enumerate(paragraphs):
        sentences = [part for s in SENTENCE_END_RE.split(" ".join(para.split())) if s for part in _split_long(s)]
        chunk: List[str] = []
        for sentence in sentences:
            size = len(sentence.split())
            words = sum(len(s.split()) for s in chunk) + size
            if size <= CLIPPED_WORDS:
                full = words > MAX_WORDS + CLIPPED_SLACK
            else:
                full = len(chunk) >= MAX_SENTENCES or words > MAX_WORDS
            if chunk and full:
                lines.append(Line(len(lines) + 1, None, " ".join(chunk), pi))
                chunk = []
            chunk.append(sentence)
        if chunk:
            lines.append(Line(len(lines) + 1, None, " ".join(chunk), pi))
    return Script(mode="narration", lines=lines, speakers=[])


def _split_long(sentence: str) -> List[str]:
    """Break a sentence too long for one take at its most central semicolon, or else colon."""
    if len(sentence.split()) <= MAX_WORDS:
        return [sentence]
    for mark in ("; ", ": "):
        cuts = [m.start() for m in re.finditer(mark, sentence)]
        if cuts:
            cut = min(cuts, key=lambda c: abs(c - len(sentence) / 2))
            rest = sentence[cut + len(mark):].lstrip()
            return _split_long(sentence[:cut] + ".") + _split_long(rest[:1].upper() + rest[1:])
    return [sentence]


def default_voices(speakers: List[str], voices: Sequence[str]) -> Dict[str, str]:
    return {name: voices[i % len(voices)] for i, name in enumerate(speakers)}
