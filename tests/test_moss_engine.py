import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
import pyloudnorm
import soundfile as sf

from moss_engine import FRAMES_PER_SECOND, MossEngine, master, moss_text
from studio_script import runaway_limit

SR = 24000


def tone(seconds, level=0.05, sr=SR):
    t = np.arange(int(seconds * sr)) / sr
    return (level * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) / 2).astype(np.float32)


class FakeModel:
    """Says a second of tone for anything, and remembers what it was asked."""

    def __init__(self):
        self.encoded, self.asked, self.says = [], [], tone(1.0)

    def encode_reference_audio(self, audio, sample_rate=None):
        self.encoded.append((np.array(audio), sample_rate))
        return f"codes {len(self.encoded)}"

    def generate(self, **options):
        self.asked.append({**options, "random": float(mx.random.uniform())})
        yield SimpleNamespace(audio=mx.array(self.says), sample_rate=SR)


class TextTests(unittest.TestCase):
    def test_pauses_become_moss_markers(self):
        self.assertEqual(moss_text("Wait <p:500> what?"), "Wait [pause 0.5s] what?")
        self.assertEqual(moss_text("<p:900><p:200> Go."), "[pause 0.9s][pause 0.2s] Go.")
        self.assertEqual(moss_text("One <p:1250> two."), "One [pause 1.25s] two.")
        self.assertEqual(moss_text("No pause."), "No pause.")


class MasterTests(unittest.TestCase):
    def loudness(self, a):
        return pyloudnorm.Meter(SR).integrated_loudness(a.astype(np.float64))

    def test_quiet_and_loud_takes_end_up_equally_loud(self):
        for level in (0.03, 0.1, 0.9):
            self.assertAlmostEqual(self.loudness(master(tone(3, level), SR)), -16, delta=0.3)

    def test_peaks_stay_below_the_ceiling(self):
        a = tone(3, 0.05)
        a[30000:30040] = 0.9
        out = master(a, SR)
        self.assertLessEqual(np.abs(out).max(), 10 ** (-1.3 / 20))
        self.assertAlmostEqual(self.loudness(out), -16, delta=0.5)

    def test_length_is_kept_and_silence_stays_silent(self):
        self.assertEqual(len(master(tone(0.2), SR)), int(0.2 * SR))
        self.assertEqual(np.abs(master(np.zeros(SR, dtype=np.float32), SR)).max(), 0)

    def test_rumble_is_cut(self):
        t = np.arange(3 * SR) / SR
        rumble = 0.2 * np.sin(2 * np.pi * 20 * t)
        out = master((tone(3, 0.2) + rumble).astype(np.float32), SR)
        spectrum = np.abs(np.fft.rfft(out))
        self.assertLess(spectrum[60], spectrum[660] / 5)  # 20 Hz against 220 Hz


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.clip("narrator", tone(5))
        self.model = FakeModel()
        self.engine = MossEngine(self.root / "model", lambda name: self.root / f"{name}.wav",
                                 load=lambda path, lazy: self.model)

    def clip(self, name, audio, sr=SR):
        sf.write(str(self.root / f"{name}.wav"), audio, sr)

    def say(self, text="Hello there.", voice="narrator", seed=1):
        return self.engine.generate(text, voice=voice, seed=seed, output=self.root / "job" / "line.wav")

    def test_writes_a_24_khz_take_and_returns_its_length(self):
        path, duration, elapsed = self.say()
        info = sf.info(str(path))
        self.assertEqual((info.samplerate, info.channels, info.subtype), (24000, 1, "PCM_24"))
        self.assertEqual((info.duration, duration), (1.0, 1.0))
        self.assertGreaterEqual(elapsed, 0)

    def test_asks_for_english_in_the_clips_voice_with_moss_pauses(self):
        self.say("Wait <p:500> what?")
        asked = self.model.asked[0]
        self.assertEqual((asked["text"], asked["language"], asked["prompt_audio_codes"]),
                         ("Wait [pause 0.5s] what?", "English", "codes 1"))

    def test_the_length_cap_is_a_little_past_the_runaway_limit(self):
        for text in ("Hi.", "word " * 40, "Wait <p:3000> what?"):
            self.say(text)
            seconds = self.model.asked[-1]["max_tokens"] / FRAMES_PER_SECOND
            self.assertGreater(seconds, runaway_limit(text) + 1)
            self.assertLess(seconds, runaway_limit(text) + 8)

    def test_the_same_seed_gives_the_same_take(self):
        for seed in (5, 6, 5):
            self.say(seed=seed)
        a, b, c = (x["random"] for x in self.model.asked)
        self.assertEqual(a, c)
        self.assertNotEqual(a, b)

    def test_a_clip_is_read_once_until_it_changes(self):
        self.say(), self.say()
        self.assertEqual(len(self.model.encoded), 1)
        self.clip("narrator", tone(6))
        self.say()
        self.assertEqual(len(self.model.encoded), 2)

    def test_stereo_at_another_rate_becomes_mono_24_khz(self):
        a = tone(4, sr=44100)
        self.clip("zoe", np.stack([a, a], axis=1), 44100)
        self.say(voice="zoe")
        audio, sr = self.model.encoded[0]
        self.assertEqual((audio.shape, sr), ((4 * SR,), SR))

    def test_unusable_clips_are_refused_in_plain_words(self):
        self.clip("short", tone(2))
        self.clip("long", tone(61))
        (self.root / "broken.wav").write_bytes(b"nope")
        for name, words in (("short", "3 to 60 seconds"), ("long", "3 to 60 seconds"), ("broken", "Can't read"),
                            ("gone", "Can't read")):
            with self.assertRaisesRegex(ValueError, words) as cm:
                self.say(voice=name)
            self.assertIn(f"'{name}'", str(cm.exception))

    def test_an_empty_take_is_an_error(self):
        self.model.says = np.zeros(0, dtype=np.float32)
        with self.assertRaisesRegex(RuntimeError, "no sound"):
            self.say()


if __name__ == "__main__":
    unittest.main()
