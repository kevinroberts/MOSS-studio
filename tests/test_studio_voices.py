import shutil
import tempfile
import unittest
from pathlib import Path

from studio_voices import Voices
from tests.test_studio_jobs import StudioCase, wait_for


class VoicesTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.folder = self.root / "voices"

    def clips(self, *names, folder=None):
        folder = folder or self.folder
        folder.mkdir(parents=True, exist_ok=True)
        for name in names:
            (folder / name).write_bytes(b"RIFF")

    def test_narrator_comes_first_then_the_alphabet(self):
        self.clips("zoe.wav", "narrator-2.wav", "narrator.wav", "Anna.wav")
        self.assertEqual(Voices(self.folder).names(), ("narrator", "Anna", "narrator-2", "zoe"))

    def test_only_visible_wav_files_count(self):
        self.clips("narrator.wav", "._narrator.wav", ".DS_Store", "notes.txt", "LOUD.WAV")
        self.assertEqual(Voices(self.folder).names(), ("narrator", "LOUD"))

    def test_a_new_clip_shows_up_at_once(self):
        self.clips("narrator.wav")
        voices = Voices(self.folder)
        voices.names()
        self.clips("zoe.wav")
        self.assertEqual(voices.names(), ("narrator", "zoe"))
        self.assertEqual(voices.path("zoe"), self.folder / "zoe.wav")

    def test_a_missing_voice_says_so(self):
        self.clips("narrator.wav")
        for name in ("gone", "../narrator", ""):
            with self.assertRaisesRegex(ValueError, "no voice"):
                Voices(self.folder).path(name)

    def test_bundled_clips_are_copied_only_the_first_time(self):
        bundled = self.root / "bundled"
        self.clips("narrator.wav", "narrator-2.wav", folder=bundled)
        self.assertEqual(Voices(self.folder, bundled).names(), ("narrator", "narrator-2"))
        (self.folder / "narrator-2.wav").unlink()
        self.assertEqual(Voices(self.folder, bundled).names(), ("narrator",))  # a voice removed on purpose stays away


class StudioVoicesTests(StudioCase):
    def test_the_studio_sees_a_new_voice_without_a_restart(self):
        s = self.make()
        names = ["narrator"]
        s._voices = lambda: tuple(names)
        with self.assertRaises(ValueError):
            s.preview("Hi.", voice="zoe")
        names.append("zoe")
        self.assertEqual(s.preview("Hi.", voice="zoe")["lines"][0]["voice"], "zoe")

    def test_no_voices_at_all_is_a_plain_error(self):
        s = self.make()
        s._voices = lambda: ()
        for script in ("Hi.", "A: Hi."):
            with self.assertRaisesRegex(ValueError, "no voices"):
                s.create_job(script)

    def test_dialog_with_one_voice_gives_it_to_everyone(self):
        s = self.make()
        s._voices = lambda: ("narrator",)
        j = wait_for(s, s.create_job("A: one.\nB: two.")["id"])
        self.assertEqual([l["voice"] for l in j["lines"]], ["narrator", "narrator"])


if __name__ == "__main__":
    unittest.main()
