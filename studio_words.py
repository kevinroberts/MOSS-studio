"""Compare what a listener heard in a take with the words it should say."""

import re
from difflib import SequenceMatcher
from typing import List, Tuple

Problem = Tuple[str, str]  # (expected words, heard words); either may be empty

PAUSE_RE = re.compile(r"<p:\d+>")
WORD_RE = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# Scripts spell letters out for the voice ("four ay em"); a listener writes the letters.
LETTERS = {"ay": "a", "cee": "c", "ee": "e", "ef": "f", "aitch": "h", "el": "l", "em": "m", "en": "n", "ess": "s",
           "tee": "t", "vee": "v", "zee": "z", "zed": "z",
           "grey": "gray", "saint": "st",  # and words with a second spelling of their own
           "doctor": "dr", "mister": "mr", "missus": "mrs", "miz": "ms"}
# Scripts spell numbers out too; a listener writes digits and symbols, and not in a predictable way.
NUMBERS = frozenset(
    "zero oh one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen "
    "seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety hundred thousand million "
    "billion trillion and a point percent dollars dollar cents pounds euros degrees first second third fourth fifth "
    "sixth seventh eighth ninth tenth "
    "eleventh twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth thirtieth "
    "twenties thirties forties fifties sixties seventies eighties nineties".split())
NEGATIONS = frozenset(("no", "not"))
# Spellings that are the same word aloud. Both sides are rewritten, so a rule may produce a word that doesn't exist, but
# never one key for two words that sound different. Counting shared letters can't do this: diary/dairy score like
# centre/center.
SPELLINGS = tuple((re.compile(pattern), key) for pattern, key in (
    (r"'ve$", "have"), (r"'s$", "is"), (r"'", ""),
    (r"^storey", "story"), (r"^sceptic", "skeptic"), (r"^practis", "practic"), (r"^programme", "program"),
    (r"([bt])re(?=(s|is)?$)", r"\1er"), (r"ntred$", "ntered"),  # centre, metres, centred
    (r"our", "or"), (r"ogue", "og"), (r"ence", "ense"), (r"dgement", "dgment"), (r"anae", "ane"),
    (r"is(?=e|ing|ation|able)", "iz"), (r"ys(?=e|ing)", "yz"),
    (r"iy(?=[aeo])", "i"),  # Priya
    (r"([b-df-hj-np-tv-z])\1", r"\1"),  # travelling, Allison
))
ENDINGS = ("s", "es", "d", "ed")  # too quiet to tell after a word of four letters or more


def _words(text: str) -> List[str]:
    text = PAUSE_RE.sub(" ", text.lower()).replace("’", "'")
    return [LETTERS.get(w, w) for w in WORD_RE.findall(text)]


def _has_digit(word: str) -> bool:
    return any(ch.isdigit() for ch in word)


def _is_noise(expected: List[str], heard: List[str]) -> bool:
    if any(map(_has_digit, heard)) and any(w in NUMBERS for w in expected):
        expected = [w for w in expected if w not in NUMBERS]
        heard = [w for w in heard if not _has_digit(w)]
        if not expected and not heard:
            return True
    if ("".join(map(_spelling, expected)) == "".join(map(_spelling, heard))
            or _spelling("".join(expected)) == _spelling("".join(heard))):
        return True  # also shopfronts/shop fronts, soulless/soul less
    if not expected:
        return False  # an extra word, however small: "Yes. Yes." for "Yes."
    if not heard:
        return len(expected) == 1 and _is_tiny(*expected)
    return len(expected) == len(heard) and all(map(_sounds_same, expected, heard))


def _is_tiny(*words: str) -> bool:
    """a/the, in/and: too short for a listener to tell apart."""
    return all(len(w) <= 3 for w in words) and not NEGATIONS.intersection(words)


def _spelling(word: str) -> str:
    for pattern, key in SPELLINGS:
        word = pattern.sub(key, word)
    return word


def _sounds_same(a: str, b: str) -> bool:
    if _is_tiny(a, b) or _spelling(a) == _spelling(b):
        return True
    short, long = sorted((_spelling(w.replace("'", "")) for w in (a, b)), key=len)
    return short == long or len(short) >= 4 and long.startswith(short) and long[len(short):] in ENDINGS


def word_problems(expected: str, heard: str) -> List[Problem]:
    """Words that were said wrong, left out or added. Spelling, digits and tiny words don't count, unless one was added."""
    a, b = _words(expected), _words(heard)
    return [(" ".join(a[i:j]), " ".join(b[k:l]))
            for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
            if op != "equal" and not _is_noise(a[i:j], b[k:l])]


def left_out(expected: str, heard: str) -> bool:
    """Whether some word of the script was not heard at all, not even as another word."""
    return any(op == "delete" for op, *_ in SequenceMatcher(None, _words(expected), _words(heard), autojunk=False).get_opcodes())


def same_words(a: str, b: str) -> bool:
    return _words(a) == _words(b)


def badness(problems: List[Problem]) -> int:
    """How much of a take is wrong, in letters."""
    return sum(_size(p) for p in problems)


def _size(problem: Problem) -> int:
    return max(len(problem[0]), len(problem[1]))


def describe_problems(problems: List[Problem], most: int = 2) -> str:
    parts = []
    for expected, heard in sorted(problems, key=_size, reverse=True)[:most]:
        if not heard:
            parts.append(f"“{expected}” is missing")
        elif not expected:
            parts.append(f"extra words “{heard}”")
        else:
            parts.append(f"heard “{heard}” instead of “{expected}”")
    if len(problems) > most:
        parts.append(f"and {len(problems) - most} more")
    return "; ".join(parts)
