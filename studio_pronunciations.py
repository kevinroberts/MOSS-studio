"""How to say words the model gets wrong: a small saved list of respellings, applied just before a line is spoken.

MOSS has no pronunciation dictionary. It guesses from spelling, so "Armageddon" gets a soft g; "Arma ghedden"
doesn't. Only the model sees the respelling: previews, captions and the word check keep the script's own words.
"""

import json
import re
import sys
import threading
from pathlib import Path
from typing import Dict, List, Optional

MAX_WORD_CHARS = 80
MAX_SAY_CHARS = 160
LETTER_RE = re.compile(r"[^\W\d_]")


class Pronunciations:
    def __init__(self, path: Optional[Path] = None):
        """Without a path the list lives in memory only."""
        self._path = path
        self._lock = threading.Lock()
        self._use(self._load())

    def list(self) -> List[dict]:
        return [{"word": word, "say": say} for word, say in self._says.items()]

    def set(self, word: str, say: str) -> None:
        """Add an entry, or replace the one for the same word in any case."""
        word, say = " ".join(str(word).split()), " ".join(str(say).split())
        if not LETTER_RE.search(word) or not LETTER_RE.search(say):
            raise ValueError("Give a word and how to say it, both with letters.")
        if len(word) > MAX_WORD_CHARS or len(say) > MAX_SAY_CHARS:
            raise ValueError(f"A word can be at most {MAX_WORD_CHARS} characters and its respelling {MAX_SAY_CHARS}.")
        if re.search(r"[<>\[\]]", word + say):
            raise ValueError("Tones and pauses belong in the script, not in the pronunciation list.")
        with self._lock:
            self._save({**self._without(word), word: say})

    def remove(self, word: str) -> None:
        with self._lock:
            rest = self._without(word)
            if len(rest) == len(self._says):
                raise KeyError(word)
            self._save(rest)

    def apply(self, text: str) -> str:
        """The text as the model should read it."""
        pattern, by_key = self._matcher
        if pattern is None:
            return text

        def respell(m: re.Match) -> str:
            say = by_key[_key(m.group())]
            return say[0].upper() + say[1:] if m.group()[0].isupper() else say

        return pattern.sub(respell, text)

    def _without(self, word: str) -> Dict[str, str]:
        return {w: s for w, s in self._says.items() if _key(w) != _key(word)}

    def _use(self, says: Dict[str, str]) -> None:
        self._says = dict(sorted(says.items(), key=lambda entry: _key(entry[0])))
        # One pass, longest first: a phrase beats a word in it, and a respelling is never respelled again.
        words = sorted(self._says, key=len, reverse=True)
        pattern = "|".join(r"\s+".join(map(re.escape, w.split())).replace("'", "['’]") for w in words)
        self._matcher = (re.compile(rf"(?<!\w)(?:{pattern})(?!\w)", re.IGNORECASE) if words else None,
                         {_key(w): s for w, s in self._says.items()})

    def _load(self) -> Dict[str, str]:
        if self._path is None or not self._path.exists():
            return {}
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            if not isinstance(data, dict) or not all(isinstance(s, str) and w and s for w, s in data.items()):
                raise ValueError("it should be one object of words and respellings")
            return data
        except ValueError as exc:
            aside = self._path.with_suffix(".damaged.json")
            self._path.replace(aside)
            print(f"moss-studio: can't read the pronunciation list ({exc}); moved it to {aside}",
                  file=sys.stderr, flush=True)
            return {}

    def _save(self, says: Dict[str, str]) -> None:
        if self._path is not None:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(says, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self._path)
        self._use(says)


def _key(word: str) -> str:
    return " ".join(word.lower().replace("’", "'").split())
