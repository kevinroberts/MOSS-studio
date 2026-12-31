"""Find sounds in a take that belong to none of its words: an "um", a false start, a burst of noise.

Whisper leaves these out of its text, so comparing words can't show them. What shows is a loud sound outside the times
of the words. Many of those are the end of a word that was timed too short. So a sound counts as stray only when the
same words are heard again with that sound silenced; the caller does that second listen.
"""

from typing import List, Sequence, Tuple

import numpy as np

from studio_words import left_out

Span = Tuple[float, float]  # seconds
WINDOW_S = 0.01
JOIN_S = 0.08  # a shorter silence is inside one sound
LOUD_DB = 24  # below the loud parts of the line: sound; further down: breath and room
STRAY_DB = 8  # a stray sound is at most this far below the average of its line
SLACK_S = 0.05  # word times are about this exact
MIN_S = 0.25  # shorter ones after a word are mostly its last consonant
MIN_AT_START_S = 0.15


def stray_candidates(audio: np.ndarray, sr: int, words: Sequence[Sequence], script: str) -> List[Span]:
    """Sounds that no word in `words` ([word, start, end], as heard) accounts for."""
    if not words or left_out(script, " ".join(w[0] for w in words)):
        return []  # an unheard word of the script may be the very sound
    found = []
    average = _db(audio)
    for start, end in _sounds(audio, sr):
        middles = [(w[1] + w[2]) / 2 for w in words]
        if any(start <= m <= end for m in middles):
            continue
        before = [w for w, m in zip(words, middles) if m < start]
        after = [w for w, m in zip(words, middles) if m > end]
        if before and start < before[-1][2] + SLACK_S or after and end > after[0][1] + SLACK_S:
            continue
        if end - start < (MIN_S if before else MIN_AT_START_S):
            continue
        if _db(audio[int(start * sr):int(end * sr)]) >= average - STRAY_DB:
            found.append((start, end))
    return found


def silenced(audio: np.ndarray, sr: int, span: Span) -> np.ndarray:
    out = audio.copy()
    out[max(0, int((span[0] - 0.03) * sr)):int((span[1] + 0.03) * sr)] = 0
    return out


def _db(audio: np.ndarray) -> float:
    return 20 * float(np.log10(np.sqrt(np.mean(np.square(audio))) + 1e-6)) if len(audio) else -120.0


def _sounds(audio: np.ndarray, sr: int) -> List[Span]:
    size = int(sr * WINDOW_S)
    count = len(audio) // size
    if count < 3:
        return []
    level = 20 * np.log10(np.sqrt(np.mean(np.square(audio[:count * size].reshape(count, size)), axis=1)) + 1e-6)
    level = np.convolve(level, np.ones(3) / 3, "same")
    top = np.percentile(level, 90)
    if top < -60:
        return []  # nothing but silence
    runs: List[List[int]] = []
    for i in np.flatnonzero(level > top - LOUD_DB):
        if runs and i - runs[-1][1] <= JOIN_S / WINDOW_S:
            runs[-1][1] = i + 1
        else:
            runs.append([i, i + 1])
    return [(float(a * WINDOW_S), float(b * WINDOW_S)) for a, b in runs]
