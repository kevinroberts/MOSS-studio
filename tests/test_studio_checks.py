import json
import threading
import time
import unittest
from pathlib import Path

from studio_checks import CARRIER, CheckBusy, KnownWords, respellings, uncommon_words
from studio_pronunciations import Pronunciations
from tests.test_studio_jobs import FakeEngine, StudioCase, wait_for


class UncommonWordsTests(unittest.TestCase):
    def test_picks_words_that_are_not_everyday_ones(self):
        self.assertEqual(uncommon_words("Bill went home feeling queasy. The children phoned the morning paper."),
                         ["queasy", "phoned"])

    def test_each_word_once_however_it_is_written(self):
        self.assertEqual(uncommon_words("Gametes, gametes and GAMETES; the queasy, queasy’s."), ["gametes", "queasy"])

    def test_names_keep_their_capital(self):
        self.assertEqual(uncommon_words("He met Fulvio. Queasy men, queasy boys."), ["Fulvio", "queasy"])

    def test_plurals_of_common_words_are_common(self):
        self.assertEqual(uncommon_words("mothers governments"), [])

    def test_skips_short_words_contractions_letters_and_pauses(self):
        self.assertEqual(uncommon_words("Ova, they'd <p:500> T-P-G-M third-class."), [])


class RespellingTests(unittest.TestCase):
    def test_tries_sound_spellings_and_syllable_breaks(self):
        self.assertIn("foned", respellings("phoned"))
        self.assertIn("kweezy", respellings("queasy"))
        self.assertIn("cor-tex", respellings("cortex"))
        self.assertIn("soul-less", respellings("soulless"))
        self.assertTrue(respellings("sceptically")[0].startswith("skep"))

    def test_never_the_word_itself_nor_repeats_and_only_a_few(self):
        for word in ("queasy", "Armageddon", "irreversibly", "Himalayan", "strengths", "nth", "aa"):
            tries = respellings(word)
            self.assertNotIn(word.lower(), tries)
            self.assertEqual(len(tries), len(set(tries)))
            self.assertLessEqual(len(tries), 8)


class KnownWordsTests(StudioCase):
    def test_remembers_words_per_voice(self):
        path = self.root / "deep" / "known.json"
        KnownWords(path).add("male", "Cortex")
        again = KnownWords(path)
        self.assertTrue(again.has("male", "cortex"))
        self.assertFalse(again.has("female", "cortex"))

    def test_a_damaged_file_only_means_checking_again(self):
        path = self.root / "known.json"
        for junk in ("{nope", "[]", '{"male": 3}'):
            path.write_text(junk)
            known = KnownWords(path)
            self.assertFalse(known.has("male", "cortex"))
            known.add("male", "cortex")
            self.assertTrue(KnownWords(path).has("male", "cortex"))


class SoundListener:
    """Hears what a take of `CARRIER.format(x)` sounds like: `sounds` maps a spelling to what is heard for it."""

    def __init__(self, engine, **sounds):
        self.engine, self.sounds, self.deaf = engine, sounds, False

    def hear(self, path):
        if self.deaf:
            return None
        if Path(path).name.startswith("reference"):
            return Path(path).read_text()
        said = self.engine.calls[-1]["text"]
        for spelling, heard in self.sounds.items():
            said = said.replace(CARRIER.format(spelling), CARRIER.format(heard))
        return said

    def close(self):
        pass


class CheckCase(StudioCase):
    def start(self, engine=None, sounds=None, reference=None, **kw):
        self.engine = engine or FakeEngine()
        self.listener = SoundListener(self.engine, **(sounds or {}))
        ref = reference or {}

        def say(text, path):
            for word, heard in ref.items():
                text = text.replace(word, heard)
            Path(path).write_text(text)
        return self.make(self.engine, listener=self.listener, reference=say, **kw)

    def finish(self, check, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            view = self.studio.checks.get(check["id"])
            if view["status"] == "done":
                return view
            time.sleep(0.01)
        self.fail(f"check stuck: {view}")

    def said(self):
        return [c["text"] for c in self.engine.calls]


class CheckTests(CheckCase):
    def test_a_word_said_right_is_not_listed(self):
        self.start()
        done = self.finish(self.studio.checks.create("He felt queasy."))
        self.assertEqual((done["progress"], done["words"]), ({"done": 1, "total": 1}, []))
        self.assertTrue(all(t == CARRIER.format("queasy") for t in self.said()))
        self.assertEqual({c["voice"] for c in self.engine.calls}, {"narrator"})

    def test_the_rarest_words_get_two_takes_and_others_one(self):
        self.start()
        self.finish(self.studio.checks.create("The cortex of gametes."))  # cortex is in the word file, gametes isn't
        self.assertEqual(self.said(), [CARRIER.format("cortex")] + [CARRIER.format("gametes")] * 2)
        self.assertEqual(len({c["seed"] for c in self.engine.calls[1:]}), 2)

    def test_a_wrong_word_comes_with_a_tested_respelling(self):
        self.start(sounds={"cortex": "Cortez"})
        self.listener.sounds.update({"kortex": "Cortez", "cor-tex": "cortex"})
        done = self.finish(self.studio.checks.create("The cortex."))
        [w] = done["words"]
        self.assertEqual((w["word"], w["status"], w["heard"], w["suggestion"]), ("cortex", "wrong", "Cortez", "cor-tex"))
        self.assertGreaterEqual(self.said().count(CARRIER.format("cor-tex")), 2)
        self.assertEqual(self.studio.pronunciations.list(), [])  # suggesting isn't saving

    def test_a_word_no_spelling_fixes_has_no_suggestion(self):
        self.start(sounds={"cortex": "Cortez"})
        self.listener.sounds.update({s: "Cortez" for s in respellings("cortex")})
        [w] = self.finish(self.studio.checks.create("The cortex."))["words"]
        self.assertEqual((w["status"], w["suggestion"]), ("wrong", None))
        self.assertEqual({t["say"] for t in w["tried"]}, set(respellings("cortex")))

    def test_a_word_the_listener_mishears_from_any_voice_is_fine(self):
        self.start(sounds={"phoned": "fond"}, reference={"phoned": "fond"})
        self.assertEqual(self.finish(self.studio.checks.create("She phoned."))["words"], [])

    def test_a_word_heard_as_its_homophone_is_fine(self):
        # The reference voice makes the same recording for both, and the listener writes neither for it.
        self.start(sounds={"scent": "sent", "cortex": "Cortez"}, reference={"scent": "qqq", "sent": "qqq"})
        done = self.finish(self.studio.checks.create("The scent of cortex."))
        self.assertEqual([w["word"] for w in done["words"]], ["cortex"])

    def test_without_a_reference_voice_the_script_decides(self):
        def broken(text, path):
            raise OSError("no say here")
        self.engine = FakeEngine()
        self.make(self.engine, listener=SoundListener(self.engine, phoned="fond"), reference=broken)
        [w] = self.finish(self.studio.checks.create("She phoned."))["words"]
        self.assertEqual(w["word"], "phoned")

    def test_words_in_the_pronunciation_list_are_skipped(self):
        p = Pronunciations()
        p.set("queasy", "kweezy")
        self.start(pronunciations=p)
        self.assertEqual(self.finish(self.studio.checks.create("Queasy cortex."))["progress"]["total"], 1)

    def test_words_that_passed_are_not_checked_again(self):
        self.start(sounds={"phoned": "fund"}, known_words=self.root.parent / f"{self.root.name}-known.json")
        self.addCleanup(lambda: (self.root.parent / f"{self.root.name}-known.json").unlink(missing_ok=True))
        self.finish(self.studio.checks.create("Cortex phoned."))
        again = self.finish(self.studio.checks.create("Cortex phoned."))
        self.assertEqual((again["progress"]["total"], [w["word"] for w in again["words"]]), (1, ["phoned"]))
        self.assertEqual(self.finish(self.studio.checks.create("Cortex.", again=True))["progress"]["total"], 1)

    def test_nothing_uncommon_is_done_at_once(self):
        self.start()
        self.assertEqual(self.studio.checks.create("The children.")["status"], "done")

    def test_each_word_is_checked_in_the_voice_of_its_line(self):
        self.start()
        self.finish(self.studio.checks.create("Ann: Cortex.\nBob: He phoned."))
        self.assertEqual({(c["text"], c["voice"]) for c in self.engine.calls},
                         {(CARRIER.format("Cortex"), "narrator"),
                          (CARRIER.format("phoned"), "narrator-2")})

    def test_one_failing_word_does_not_stop_the_rest(self):
        engine = FakeEngine()
        real = engine.generate

        def generate(text, **kw):
            if "cortex" in text:
                raise RuntimeError("model fell over")
            return real(text, **kw)
        engine.generate = generate
        self.start(engine)
        done = self.finish(self.studio.checks.create("The cortex; he phoned."))
        self.assertEqual([(w["word"], w["status"], w["error"]) for w in done["words"]],
                         [("cortex", "error", "model fell over")])

    def test_a_listener_that_stops_does_not_pass_words(self):
        self.start()
        self.listener.deaf = True
        [w] = self.finish(self.studio.checks.create("The cortex."))["words"]
        self.assertEqual(w["status"], "error")
        self.assertIn("listen", w["error"])

    def test_needs_a_listener(self):
        self.make()
        with self.assertRaisesRegex(ValueError, "uv"):
            self.studio.checks.create("The cortex.")

    def test_one_check_at_a_time_and_delete_stops_it(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        self.start(FakeEngine(gate=gate))
        first = self.studio.checks.create("The cortex phoned Fulvio.")
        with self.assertRaises(CheckBusy):
            self.studio.checks.create("The cortex.")
        self.studio.checks.delete(first["id"])
        self.assertIsNone(self.studio.checks.get(first["id"]))
        gate.set()
        self.finish(self.studio.checks.create("The gametes."))
        self.assertNotIn(CARRIER.format("Fulvio"), self.said())
        self.assertFalse((self.root / first["id"]).exists())
        with self.assertRaises(KeyError):
            self.studio.checks.delete(first["id"])

    def test_renders_still_work_and_the_model_is_never_shared(self):
        self.start()
        check = self.studio.checks.create("The cortex phoned.")
        job = self.studio.create_job("Hello there.")
        self.assertEqual(wait_for(self.studio, job["id"])["status"], "done")
        self.finish(check)
        self.assertEqual(self.said()[-1], "Hello there.")  # first come, first served

    def test_old_checks_are_forgotten_with_their_files(self):
        self.start(ttl_s=60)
        check = self.finish(self.studio.checks.create("The cortex."))
        self.studio.cleanup(time.time() + 61)
        self.assertIsNone(self.studio.checks.get(check["id"]))
        self.assertFalse((self.root / check["id"]).exists())


class TryTests(CheckCase):
    def test_try_your_own_spellings_for_a_listed_word(self):
        self.start(sounds={"cortex": "Cortez"})
        self.listener.sounds.update({s: "Cortez" for s in respellings("cortex")}, corrtecks="cortex", kawtex="caught")
        check = self.finish(self.studio.checks.create("The cortex."))
        self.studio.checks.try_spellings(check["id"], "Cortex", ["kawtex", " corrtecks "])
        [w] = self.finish(check)["words"]
        self.assertEqual(w["suggestion"], "corrtecks")
        self.assertEqual([(t["say"], t["ok"], t["heard"]) for t in w["tried"][-2:]],
                         [("kawtex", False, "caught"), ("corrtecks", True, "cortex")])

    def test_refuses_unknown_words_and_bad_spellings(self):
        self.start(sounds={"cortex": "Cortez"})
        check = self.finish(self.studio.checks.create("The cortex."))
        with self.assertRaises(KeyError):
            self.studio.checks.try_spellings(check["id"], "gametes", ["x"])
        with self.assertRaises(KeyError):
            self.studio.checks.try_spellings("nope", "cortex", ["x"])
        for bad in ([], ["  "], ["<p:500>"], ["a"] * 9, ["x" * 200]):
            with self.assertRaises(ValueError):
                self.studio.checks.try_spellings(check["id"], "cortex", bad)


class ListenTests(CheckCase):
    def test_the_wrong_take_and_the_suggestion_can_be_heard(self):
        self.start(sounds={"cortex": "Cortez", "kortex": "Cortez"})
        [w] = self.finish(check := self.studio.checks.create("The cortex."))["words"]
        for which in ("wrong", "suggestion"):
            self.assertEqual(w[f"{which}_url"], f"/api/checks/{check['id']}/words/{w['n']}/{which}.wav")
            self.assertTrue(self.studio.checks.audio(check["id"], w["n"], which).is_file())
        self.assertIsNone(self.studio.checks.audio(check["id"], 99, "wrong"))
        self.assertIsNone(self.studio.checks.audio("nope", 1, "wrong"))
        self.assertEqual(len(list((self.root / check["id"]).iterdir())), 2)  # everything else is thrown away


if __name__ == "__main__":
    unittest.main()
