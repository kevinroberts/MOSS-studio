import json
import tempfile
import unittest
from pathlib import Path

from studio_pronunciations import Pronunciations
from tests.test_studio_jobs import StudioCase, wait_for


def made(**words):
    p = Pronunciations()
    for word, say in words.items():
        p.set(word, say)
    return p


class ApplyTests(unittest.TestCase):
    def test_without_entries_the_text_is_unchanged(self):
        self.assertEqual(Pronunciations().apply("Keep <p:500> this."), "Keep <p:500> this.")

    def test_whole_words_in_any_case(self):
        p = made(Armageddon="Arma ghedden", amoral="aymoral")
        self.assertEqual(p.apply("Armageddon, or an amoral ARMAGEDDON?"), "Arma ghedden, or an aymoral Arma ghedden?")
        self.assertEqual(p.apply("amorality"), "amorality")

    def test_capital_at_the_start_of_a_sentence_is_kept(self):
        self.assertEqual(made(diary="dye-ary").apply("Diary. My diary."), "Dye-ary. My dye-ary.")

    def test_possessives_keep_their_ending(self):
        p = made(Fulvio="Full-vee-oh")
        self.assertEqual(p.apply("Fulvio's and Fulvio’s."), "Full-vee-oh's and Full-vee-oh’s.")

    def test_a_phrase_wins_over_a_word_in_it(self):
        p = made(Cantor="Kan-ter")
        p.set("Cantor dust", "Canter dust")
        self.assertEqual(p.apply("Cantor made Cantor  dust."), "Kan-ter made Canter dust.")

    def test_a_replacement_is_not_replaced_again(self):
        p = made(centre="center", center="senter")
        self.assertEqual(p.apply("centre center"), "center senter")

    def test_symbols_are_taken_literally(self):
        p = made()
        p.set("a.m.", r"ay em\1")
        self.assertEqual(p.apply("Four a.m. sharp, not axmx."), r"Four ay em\1 sharp, not axmx.")


class ListTests(unittest.TestCase):
    def test_sorted_and_one_entry_per_word_whatever_the_case(self):
        p = made(roms="romz", Cantor="Kan-ter")
        p.set("cantor", "Canter")
        self.assertEqual(p.list(), [{"word": "cantor", "say": "Canter"}, {"word": "roms", "say": "romz"}])

    def test_remove(self):
        p = made(Cantor="Canter")
        p.remove("cantor")
        self.assertEqual(p.list(), [])
        self.assertEqual(p.apply("Cantor"), "Cantor")
        with self.assertRaises(KeyError):
            p.remove("cantor")

    def test_bad_entries_are_refused(self):
        for word, say in (("", "x"), ("  ", "x"), ("x", ""), ("...", "dots"), ("word", "..."), ("w" * 81, "x"),
                          ("x", "s" * 161), ("word", "[happy] word"), ("word", "<p:500> word")):
            with self.subTest(word=word, say=say), self.assertRaises(ValueError):
                Pronunciations().set(word, say)


class FileTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "new" / "pronunciations.json"

    def test_entries_survive_a_restart(self):
        Pronunciations(self.path).set("Pria", "Pree-ah")
        self.assertEqual(Pronunciations(self.path).apply("Pria"), "Pree-ah")

    def test_a_damaged_file_is_set_aside_not_overwritten(self):
        self.path.parent.mkdir()
        self.path.write_text("{oops")
        p = Pronunciations(self.path)
        self.assertEqual(p.list(), [])
        p.set("Pria", "Pree-ah")
        self.assertEqual(self.path.with_suffix(".damaged.json").read_text(), "{oops")
        self.assertEqual(json.loads(self.path.read_text()), {"Pria": "Pree-ah"})

    def test_a_failed_save_changes_nothing(self):
        p = Pronunciations(self.path)
        p.set("Pria", "Pree-ah")
        self.path.parent.chmod(0o500)
        self.addCleanup(self.path.parent.chmod, 0o700)
        with self.assertRaises(OSError):
            p.set("Cantor", "Canter")
        self.assertEqual(p.list(), [{"word": "Pria", "say": "Pree-ah"}])


class RecordingListener:
    def hear(self, path):
        return "Armageddon is here."

    def close(self):
        pass


class RenderTests(StudioCase):
    def test_only_the_voice_gets_the_respelling(self):
        studio = self.make(listener=RecordingListener(), pronunciations=made(Armageddon="Arma ghedden"))
        job = wait_for(studio, studio.create_job("Armageddon is here.", mode="narration")["id"])
        self.assertEqual([c["text"] for c in self.engines[0].calls], ["Arma ghedden is here."])
        line = job["lines"][0]
        self.assertEqual((line["text"], line["spoken"]), ("Armageddon is here.", "Arma ghedden is here."))
        self.assertEqual((line["checked"], line["warning"]), (True, None))  # checked against the real spelling
        self.assertIn("Armageddon is here.", studio.captions(job["id"]))

    def test_a_retake_uses_an_entry_added_since(self):
        words = made()
        studio = self.make(pronunciations=words)
        job = wait_for(studio, studio.create_job("Cantor dust.", mode="narration")["id"])
        self.assertIsNone(job["lines"][0]["spoken"])
        words.set("Cantor", "Canter")
        studio.retake(job["id"], 1)
        job = wait_for(studio, job["id"])
        self.assertEqual(self.engines[0].calls[-1]["text"], "Canter dust.")
        self.assertEqual(job["lines"][0]["spoken"], "Canter dust.")

    def test_preview_shows_it(self):
        studio = self.make(pronunciations=made(Cantor="Canter"))
        lines = studio.preview("Cantor dust.\n\nPlain words.", mode="narration")["lines"]
        self.assertEqual([(l["text"], l["spoken"]) for l in lines],
                         [("Cantor dust.", "Canter dust."), ("Plain words.", None)])


if __name__ == "__main__":
    unittest.main()
