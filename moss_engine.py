"""MOSS-TTS v1.5 as Studio's engine: one take of one line, in the voice of a clip."""

import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import mlx.core as mx
import numpy as np
import pyloudnorm
import soundfile as sf
from scipy import ndimage, signal

from studio_script import PAUSE_RE, runaway_limit

SAMPLE_RATE = 24000
FRAMES_PER_SECOND = 12.5  # one token row of the model
SPARE_SECONDS = 4  # past the runaway limit, so Studio sees that a take ran on; includes the model's 32-row delay
CLIP_SECONDS = (3, 60)
LOUDNESS = -16.0  # LUFS
CEILING = 10 ** (-1.35 / 20)
MAX_GAIN_DB = 24.0


def moss_text(text: str) -> str:
    """Studio's `<p:500>` as the model's own pause marker."""
    return PAUSE_RE.sub(lambda m: f"[pause {int(m.group(1)) / 1000:g}s]", text)


def _load_moss(path: Path, lazy: bool) -> Any:
    # The model is on disk: never ask Hugging Face about it. The library reads this once, on import.
    before = os.environ.get("HF_HUB_OFFLINE")
    os.environ["HF_HUB_OFFLINE"] = "1"
    try:
        from mlx_audio.tts import load
    finally:
        if before is None:
            del os.environ["HF_HUB_OFFLINE"]
        else:
            os.environ["HF_HUB_OFFLINE"] = before
    model = load(str(path), lazy=lazy)
    # The audio decoder's weights at half precision save 3.5 GB. It still computes at full precision: the same take
    # differs by -63 dB. Done before the rest of the model is read in, so the two never add up.
    decoder = model._ensure_audio_tokenizer()
    decoder.set_dtype(mx.float16)
    mx.eval(decoder.parameters())
    mx.clear_cache()
    return model


class MossEngine:
    def __init__(self, model_dir: Path, voice_path: Callable[[str], Path], load: Callable[..., Any] = _load_moss):
        self._voice_path = voice_path
        self._codes: Dict[Tuple[str, float], Any] = {}  # (clip, when it was changed) -> what the model hears in it
        self._model = load(model_dir, lazy=True)

    def generate(self, text: str, voice: str, seed: int, output: Path) -> Tuple[Path, float, float]:
        """Write one take to `output`. Returns (path, seconds of speech, seconds it took)."""
        started = time.perf_counter()
        codes = self._voice_codes(voice)
        mx.random.seed(seed)
        try:
            take = next(self._model.generate(
                text=moss_text(text), language="English", prompt_audio_codes=codes,
                max_tokens=int((runaway_limit(text) + SPARE_SECONDS) * FRAMES_PER_SECOND)))
            audio = np.array(take.audio.astype(mx.float32)).reshape(-1)
        finally:
            mx.clear_cache()
        if not len(audio):
            raise RuntimeError("The model made no sound for this line. Try a retake.")
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(output), master(audio, SAMPLE_RATE), SAMPLE_RATE, subtype="PCM_24")
        return output, len(audio) / SAMPLE_RATE, time.perf_counter() - started

    def _voice_codes(self, voice: str) -> Any:
        path = self._voice_path(voice)
        try:
            key = str(path), path.stat().st_mtime
            if key not in self._codes:
                audio, rate = sf.read(str(path), dtype="float32", always_2d=True)
        except (OSError, RuntimeError) as exc:
            raise ValueError(f"Can't read the clip of the voice '{voice}': {exc}") from None
        if key not in self._codes:
            seconds = len(audio) / rate
            if not CLIP_SECONDS[0] <= seconds <= CLIP_SECONDS[1]:
                raise ValueError(f"The clip of the voice '{voice}' is {seconds:.0f} seconds long. "
                                 f"Use {CLIP_SECONDS[0]} to {CLIP_SECONDS[1]} seconds of speech.")
            mono = audio.mean(axis=1)
            if rate != SAMPLE_RATE:
                mono = signal.resample_poly(mono, SAMPLE_RATE, rate).astype(np.float32)
            self._codes[key] = self._model.encode_reference_audio(mx.array(mono), sample_rate=SAMPLE_RATE)
        return self._codes[key]


def master(audio: np.ndarray, rate: int) -> np.ndarray:
    """Cut rumble and bring a take to the same loudness as every other one, without clipping."""
    y = signal.sosfilt(signal.butter(2, 72, btype="highpass", fs=rate, output="sos"), np.asarray(audio, np.float64))
    before = _loudness(y, rate)
    if not np.isfinite(before) or before < -55:  # silence
        return y.astype(np.float32)
    gain, out = min(MAX_GAIN_DB, LOUDNESS - before), y
    for _ in range(4):  # limiting a peak makes a take a little quieter, so aim again
        out = _limit(y * 10 ** (gain / 20), rate)
        missing = LOUDNESS - _loudness(out, rate)
        if missing < 0.05 or gain >= MAX_GAIN_DB:
            break
        gain = min(MAX_GAIN_DB, gain + missing)
    return out.astype(np.float32)


def _loudness(y: np.ndarray, rate: int) -> float:
    padded = np.pad(y, (0, max(0, round(rate * 0.4) - len(y))))  # the meter needs 0.4 s
    with np.errstate(divide="ignore"):
        return float(pyloudnorm.Meter(rate).integrated_loudness(padded))


def _limit(y: np.ndarray, rate: int) -> np.ndarray:
    """Turn the volume down smoothly around peaks above the ceiling."""
    step = rate // 1000
    peaks = np.maximum.reduceat(np.abs(y), np.arange(0, len(y), step))
    if peaks.max() <= CEILING:
        return y
    needed = np.minimum(1.0, CEILING / np.maximum(peaks, 1e-9))
    smooth = ndimage.gaussian_filter1d(ndimage.minimum_filter1d(needed, 41), 5, truncate=3)
    out = y * np.interp(np.arange(len(y)) / step, np.arange(len(smooth)) + 0.5, smooth)
    return out * min(1.0, CEILING / max(float(np.abs(out).max()), 1e-9))
