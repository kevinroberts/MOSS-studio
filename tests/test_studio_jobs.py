import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from studio_jobs import SAMPLE_RATE, QueueFull, Studio, gaps_for, join_clips
from studio_listener import Heard
from studio_script import parse_script, runaway_limit

SR = 24000
VOICES = ("narrator", "narrator-2")


class FakeEngine:
    """Writes 0.5 s of tone per line; raises on text containing BOOM; can be gated to hold renders."""

    def __init__(self, gate=None):
        self.calls = []
        self.gate = gate

    def generate(self, text, voice="narrator", seed=697, output=None):
        if self.gate is not None:
            self.gate.wait(5)
        self.calls.append(dict(text=text, voice=voice, seed=seed))
        if "BOOM" in text:
            raise RuntimeError("model fell over")
        Path(output).parent.mkdir(parents=True, exist_ok=True)  # as MossEngine.generate does
        t = np.arange(int(0.5 * SR)) / SR
        sf.write(str(output), 0.2 * np.sin(2 * np.pi * 220 * t), SR, subtype="PCM_24")
        return output, 0.5, 0.01


def wait_for(studio, job_id, statuses=("done", "error"), timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        job = studio.get_job(job_id)
        if job["status"] in statuses:
            return job
        time.sleep(0.02)
    raise AssertionError(f"job stuck: {studio.get_job(job_id)}")


class StudioCase(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.engines = []

    def tearDown(self):
        if hasattr(self, "studio"):
            self.studio.shutdown()
        shutil.rmtree(self.root, ignore_errors=True)

    def make(self, engine=None, **kw):
        def factory():
            e = engine or FakeEngine()
            self.engines.append(e)
            return e
        kw.setdefault("use_caffeinate", False)
        self.studio = Studio(factory, self.root, lambda: VOICES, **kw)
        return self.studio


class JoinTests(unittest.TestCase):
    def test_join_clips_lengths(self):
        a, b = np.ones(SR, dtype=np.float32), np.ones(SR, dtype=np.float32)
        out = join_clips([a, b], [350], SR)
        self.assertEqual(len(out), 2 * SR + int(0.35 * SR))
        self.assertTrue(np.all(out[SR:SR + int(0.35 * SR)] == 0))

    def test_join_clips_needs_matching_gaps(self):
        with self.assertRaises(ValueError):
            join_clips([np.ones(10)], [100], SR)

    def test_gaps_dialog_and_narration(self):
        d = parse_script("A: one.\nB: two.\nA: three.")
        self.assertEqual(gaps_for(d, None), [350, 350])
        self.assertEqual(gaps_for(d, 500), [500, 500])
        text = " ".join(f"This is sentence {i}." for i in range(4)) + "\n\nNext para."
        n = parse_script(text)
        self.assertEqual(gaps_for(n, None), [300, 700])
        self.assertEqual(gaps_for(n, 200), [200, 400])


class RunawayEngine(FakeEngine):
    """Runs to a 15 s cap (no stop token) for the seeds in `bad`, like a take that never stops."""

    def __init__(self, bad):
        super().__init__()
        self.bad = bad

    def generate(self, text, voice="narrator", seed=697, output=None):
        self.calls.append(dict(text=text, seed=seed))
        secs = 15.0 if (self.bad is None or seed in self.bad) else 0.5
        t = np.arange(int(secs * SR)) / SR
        sf.write(str(output), 0.2 * np.sin(2 * np.pi * 220 * t), SR, subtype="PCM_24")
        return output, secs, 0.01


class FakeListener:
    """Hears the words in `heard` by seed, and the script's own words for any other seed."""

    def __init__(self, script, heard=None, always=None):
        self.script, self.heard, self.always = script, heard or {}, always
        self.paths, self.closed = [], 0

    def hear(self, path):
        self.paths.append(Path(path).name)
        if isinstance(self.always, Exception):
            raise self.always
        if callable(self.always):
            return self.always(len(self.paths))
        return self.heard.get(int(Path(path).stem.split("-")[-1]), self.script)

    def close(self):
        self.closed += 1


class WordCheckTests(StudioCase):
    TEXT = "They say I am dependable."

    def render(self, listener, engine=None, text=TEXT):
        s = self.make(engine=engine, listener=listener)
        j = wait_for(s, s.create_job(text, mode="narration")["id"])
        self.assertEqual(j["status"], "done")
        return j

    def test_misspoken_take_is_retried_with_a_new_seed(self):
        j = self.render(FakeListener(self.TEXT, {697: "They say I am you debatable."}))
        line = j["lines"][0]
        self.assertNotEqual(line["seed"], 697)
        self.assertIsNone(line["warning"])
        self.assertTrue(line["checked"])
        self.assertEqual(len(self.engines[0].calls), 2)
        self.assertEqual(len(list((self.root / j["id"]).glob("line-*.wav"))), 1)

    def test_never_right_keeps_the_closest_take_and_warns(self):
        heard = ["They say zero love of death.", "They say I am debatable.", "Banana bread and butter.", "They sell a dam."]
        listener = FakeListener(self.TEXT, always=lambda n: heard[n - 1])
        j = self.render(listener)
        line = j["lines"][0]
        self.assertEqual(len(self.engines[0].calls), 4)
        self.assertEqual(line["seed"], self.engines[0].calls[1]["seed"])
        self.assertIn("debatable", line["warning"])
        self.assertTrue(line["checked"])

    def test_same_mishearing_twice_stops_retrying(self):
        self.render(FakeListener(self.TEXT, always=lambda n: "They say I am you debatable."))
        self.assertEqual(len(self.engines[0].calls), 2)

    def test_the_same_extra_words_twice_are_babble_so_it_keeps_trying(self):
        heard = [f"{self.TEXT} {self.TEXT}"] * 3 + [self.TEXT]
        line = self.render(FakeListener(self.TEXT, always=lambda n: heard[n - 1]))["lines"][0]
        self.assertEqual(len(self.engines[0].calls), 4)
        self.assertIsNone(line["warning"])

    def test_listener_that_cannot_hear_leaves_the_line_unchecked(self):
        line = self.render(FakeListener(self.TEXT, always=lambda n: None))["lines"][0]
        self.assertFalse(line["checked"])
        self.assertIsNone(line["warning"])
        self.assertEqual(len(self.engines[0].calls), 1)

    def test_listener_crash_does_not_fail_the_line(self):
        line = self.render(FakeListener(self.TEXT, always=RuntimeError("whisper fell over")))["lines"][0]
        self.assertEqual(line["status"], "done")
        self.assertFalse(line["checked"])

    def test_without_a_listener_lines_are_unchecked(self):
        self.assertFalse(self.render(None)["lines"][0]["checked"])

    def test_runaway_take_is_retried_without_listening_to_it(self):
        listener = FakeListener(self.TEXT)
        j = self.render(listener, engine=RunawayEngine(bad={697}))
        self.assertEqual(listener.paths, [f"line-001-{j['lines'][0]['seed']}.wav"])

    def test_misspoken_take_beats_a_runaway_one(self):
        engine = RunawayEngine(bad=None)
        engine.bad = type("AllBut697", (), {"__contains__": lambda self, seed: seed != 697})()
        line = self.render(FakeListener(self.TEXT, {697: "They say I am you debatable."}), engine=engine)["lines"][0]
        self.assertEqual(line["seed"], 697)
        self.assertIn("debatable", line["warning"])

    def test_edited_line_is_checked_against_its_new_words(self):
        s = self.make(listener=FakeListener("We say no."))
        j = wait_for(s, s.create_job("We say no.", mode="narration")["id"])
        s.edit_line(j["id"], 1, text="Completely different words entirely.")
        j = wait_for(s, j["id"])
        self.assertIn("completely different", j["lines"][0]["warning"])

    def test_listener_is_closed_when_idle_and_on_shutdown(self):
        listener = FakeListener(self.TEXT)
        s = self.make(listener=listener, idle_unload_s=0.1)
        wait_for(s, s.create_job(self.TEXT, mode="narration")["id"])
        end = time.time() + 3
        while s.model_loaded and time.time() < end:
            time.sleep(0.02)
        self.assertEqual(listener.closed, 1)
        s.shutdown()
        self.assertEqual(listener.closed, 2)


class StrayEngine(FakeEngine):
    """Says its line from 1.0 s to 2.3 s, with a false start before it for the seeds in `bad` (None: every seed)."""

    def __init__(self, bad):
        super().__init__()
        self.bad = bad

    def generate(self, text, **options):
        output, _, _ = super().generate(text, **options)
        t = np.arange(3 * SR) / SR
        said = (t >= 1.0) & (t < 2.3)
        if self.bad is None or options["seed"] in self.bad:
            said |= t < 0.5
        a = 0.2 * np.sin(2 * np.pi * 220 * t) * said
        sf.write(str(output), a, SR, subtype="PCM_24")
        return output, 3.0, 0.01


class StraySoundTests(StudioCase):
    TEXT = "We say yes to every last one of them."
    TIMES = [["yes to every", 1.4, 1.8], ["last one of them.", 1.8, 2.3]]
    HEARD = Heard(TEXT, [["We say", 1.0, 1.4], *TIMES])

    def render(self, engine, hear=lambda path: StraySoundTests.HEARD):
        listener = FakeListener(self.TEXT)
        listener.hear = hear
        s = self.make(engine=engine, listener=listener)
        return wait_for(s, s.create_job(self.TEXT, mode="narration")["id"])

    def test_a_take_with_a_stray_sound_is_retried(self):
        engine = StrayEngine(bad={697})
        j = self.render(engine)
        self.assertEqual(len(engine.calls), 2)
        self.assertNotEqual(j["lines"][0]["seed"], 697)
        self.assertIsNone(j["lines"][0]["warning"])
        self.assertEqual(len(list((self.root / j["id"]).glob("line-*"))), 1)  # nor any silenced copy

    def test_a_clean_take_is_kept(self):
        engine = StrayEngine(bad=set())
        self.assertIsNone(self.render(engine)["lines"][0]["warning"])
        self.assertEqual(len(engine.calls), 1)

    def test_every_take_has_one_so_the_line_warns_where(self):
        engine = StrayEngine(bad=None)
        line = self.render(engine)["lines"][0]
        self.assertEqual(len(engine.calls), 4)
        self.assertIn("stray sound at 0.0 s", line["warning"])

    def test_a_sound_the_words_need_is_not_stray(self):
        engine = StrayEngine(bad=None)

        def hear(path):
            quiet = np.abs(sf.read(str(path))[0][:SR // 2]).max() < 1e-3
            return Heard("Yes to every last one of them.", self.TIMES) if quiet else self.HEARD
        self.assertIsNone(self.render(engine, hear)["lines"][0]["warning"])
        self.assertEqual(len(engine.calls), 1)

    def test_wrong_words_and_a_stray_sound_are_both_reported(self):
        heard = Heard("We say banana to every last one of them.", [["We say", 1.0, 1.4], ["banana to every", 1.4, 1.8], self.TIMES[1]])
        warning = self.render(StrayEngine(bad=None), lambda path: heard)["lines"][0]["warning"]
        self.assertIn("banana", warning)
        self.assertIn("stray sound", warning)

    def test_a_listener_that_gives_no_times_still_checks_the_words(self):
        engine = StrayEngine(bad=None)
        line = self.render(engine, lambda path: self.TEXT)["lines"][0]
        self.assertTrue(line["checked"])
        self.assertIsNone(line["warning"])


class RunawayTests(StudioCase):
    def test_runaway_limit(self):
        self.assertEqual(runaway_limit("Why?"), 2.25)  # "Why? Why?" takes 2.6 s
        self.assertEqual(runaway_limit("Wait <p:2000> what?"), 6.0)
        self.assertGreater(runaway_limit(" ".join(["word"] * 40) + "."), 25)
        self.assertGreater(runaway_limit("Wait <p:900> <p:900> <p:900> okay."), runaway_limit("Wait okay."))

    def test_runaway_take_is_retried_with_new_seed(self):
        s = self.make(engine=RunawayEngine(bad={697}))
        j = wait_for(s, s.create_job("A: Hello!")["id"])
        line = j["lines"][0]
        self.assertEqual(j["status"], "done")
        self.assertEqual(line["duration"], 0.5)
        self.assertNotEqual(line["seed"], 697)
        self.assertIsNone(line["warning"])
        self.assertEqual(len(self.engines[0].calls), 2)
        self.assertEqual(len(list((self.root / j["id"]).glob("line-*.wav"))), 1)

    def test_every_take_runs_away_keeps_one_and_warns(self):
        s = self.make(engine=RunawayEngine(bad=None))
        j = wait_for(s, s.create_job("A: Hello!")["id"])
        self.assertEqual(j["status"], "done")
        self.assertEqual(len(self.engines[0].calls), 4)
        self.assertIn("retake", j["lines"][0]["warning"])
        self.assertEqual(len(list((self.root / j["id"]).glob("line-*.wav"))), 1)


class EditTests(StudioCase):
    def test_edit_line_rerenders_only_that_line(self):
        s = self.make()
        jid = s.create_job("A: one.\nB: two.\nA: three.")["id"]
        wait_for(s, jid)
        calls = self.engines[0].calls
        calls.clear()
        j = s.edit_line(jid, 2, text="two, edited.")
        self.assertEqual(j["lines"][1]["status"], "queued")
        self.assertEqual(j["lines"][1]["text"], "two, edited.")
        self.assertIsNone(j["episode"])
        j = wait_for(s, jid)
        self.assertEqual(j["status"], "done")
        self.assertEqual([c["text"] for c in calls], ["two, edited."])
        self.assertIsNotNone(s.episode_path(jid, "wav"))

    def test_edit_validation(self):
        s = self.make()
        jid = s.create_job("A: one.")["id"]
        wait_for(s, jid)
        for kw in ({"text": "   "}, {"text": "[serious] Two."}, {"text": "x" * 2001}):
            with self.assertRaises(ValueError, msg=kw):
                s.edit_line(jid, 1, **kw)
        with self.assertRaises(KeyError):
            s.edit_line("nope", 1, text="hi")
        with self.assertRaises(IndexError):
            s.edit_line(jid, 3, text="hi")

    def test_edit_text_is_whitespace_normalised(self):
        s = self.make()
        jid = s.create_job("A: one.")["id"]
        wait_for(s, jid)
        j = s.edit_line(jid, 1, text="  two\n lines  ")
        self.assertEqual(j["lines"][0]["text"], "two lines")
        wait_for(s, jid)

    def test_edit_while_queued_updates_in_place(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.\nB: two.")["id"]
        time.sleep(0.05)
        s.edit_line(jid, 2, text="two, edited.")
        gate.set()
        wait_for(s, jid)
        self.assertEqual([c["text"] for c in self.engines[0].calls], ["one.", "two, edited."])

    def test_edit_during_render_discards_inflight_take(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.")["id"]
        time.sleep(0.05)
        s.edit_line(jid, 1, text="one, edited.")
        gate.set()
        j = wait_for(s, jid)
        self.assertEqual(j["lines"][0]["text"], "one, edited.")
        self.assertEqual([c["text"] for c in self.engines[0].calls], ["one.", "one, edited."])
        self.assertEqual(len(list((self.root / jid).glob("line-*.wav"))), 1)


class CaptionJobTests(StudioCase):
    def test_captions_none_until_done_then_srt(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("Maria: Hi <p:200> there.\nJames: Hey.")["id"]
        self.assertIsNone(s.captions(jid))
        gate.set()
        wait_for(s, jid)
        srt = s.captions(jid)
        self.assertIn("1\n00:00:00,000 --> 00:00:00,500\nMaria: Hi there.", srt)
        self.assertIn("2\n00:00:00,850 --> 00:00:01,350\nJames: Hey.", srt)
        self.assertIsNone(s.captions("nope"))

    def test_job_view_has_srt_url(self):
        s = self.make()
        j = wait_for(s, s.create_job("A: one.")["id"])
        self.assertEqual(j["episode"]["srt"], f"/api/jobs/{j['id']}/episode.srt")


class PreviewTests(StudioCase):
    def test_preview_dialog_matches_job_and_renders_nothing(self):
        s = self.make()
        p = s.preview("Maria: Hi.\nJames: Hey!", voices={"Maria": "narrator-2"})
        self.assertEqual(p["mode"], "dialog")
        self.assertEqual(p["speakers"], [{"name": "Maria", "voice": "narrator-2"},
                                         {"name": "James", "voice": "narrator-2"}])
        self.assertEqual([(l["n"], l["speaker"], l["voice"], l["text"]) for l in p["lines"]],
                         [(1, "Maria", "narrator-2", "Hi."),
                          (2, "James", "narrator-2", "Hey!")])
        self.assertEqual(self.engines, [])
        self.assertEqual(list(self.root.iterdir()), [])
        job = s.create_job("Maria: Hi.\nJames: Hey!", voices={"Maria": "narrator-2"})
        self.assertEqual([(l["speaker"], l["voice"], l["text"]) for l in job["lines"]],
                         [(l["speaker"], l["voice"], l["text"]) for l in p["lines"]])
        wait_for(s, job["id"])

    def test_preview_narration(self):
        s = self.make()
        p = s.preview("Back up first.", voice="narrator-2")
        self.assertEqual((p["mode"], p["speakers"]), ("narration", []))
        self.assertEqual((p["lines"][0]["voice"], p["lines"][0]["paragraph"]),
                         ("narrator-2", 0))

    def test_preview_errors_like_create_job(self):
        s = self.make()
        with self.assertRaises(ValueError):
            s.preview("Maria [angry]: Hi.")
        with self.assertRaises(ValueError):
            s.preview("Hi.", voice="robot")


class StatusTests(StudioCase):
    def test_status_idle(self):
        s = self.make()
        self.assertEqual(s.status(), {"model_loaded": False, "pending_lines": 0, "active": None, "waiting_for": None})

    def test_status_while_rendering(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.\nB: two.")["id"]
        time.sleep(0.1)
        st = s.status()
        self.assertEqual(st["pending_lines"], 2)
        self.assertEqual(st["active"], {"job": jid, "mode": "dialog", "done": 0, "total": 2})
        gate.set()
        wait_for(s, jid)
        time.sleep(0.05)
        st = s.status()
        self.assertEqual((st["model_loaded"], st["pending_lines"], st["active"]), (True, 0, None))


class JobTests(StudioCase):
    def test_job_renders_to_done(self):
        s = self.make()
        job = s.create_job("Maria: Hi there.\nJames: Hello.")
        self.assertEqual(job["mode"], "dialog")
        job = wait_for(s, job["id"])
        self.assertEqual(job["status"], "done")
        self.assertEqual(job["progress"], {"done": 2, "total": 2})
        wav = s.episode_path(job["id"], "wav")
        info = sf.info(str(wav))
        self.assertEqual((SAMPLE_RATE, info.samplerate), (24000, 24000))
        self.assertAlmostEqual(info.duration, 1.35, places=2)
        self.assertAlmostEqual(job["episode"]["duration"], 1.35, places=2)
        self.assertEqual(job["lines"][0]["url"], f"/api/jobs/{job['id']}/lines/1.wav")
        self.assertTrue(s.line_path(job["id"], 1).is_file())

    def test_voice_mapping_and_narration_voice(self):
        s = self.make()
        j = wait_for(s, s.create_job("A: one.\nB: two.\nC: three.", voices={"B": "narrator"})["id"])
        self.assertEqual([l["voice"] for l in j["lines"]],
                         ["narrator", "narrator", "narrator"])
        j2 = wait_for(s, s.create_job("Just narration.", voice="narrator-2")["id"])
        self.assertEqual(j2["lines"][0]["voice"], "narrator-2")

    def test_default_dialog_voices_alternate(self):
        s = self.make()
        j = wait_for(s, s.create_job("A: one.\nB: two.")["id"])
        self.assertEqual([l["voice"] for l in j["lines"]], list(VOICES))

    def test_first_take_uses_the_same_seed_every_time(self):
        s = self.make()
        wait_for(s, s.create_job("A: one.")["id"])
        self.assertEqual(self.engines[0].calls[0]["seed"], 697)

    def test_retake_changes_seed_and_rebuilds(self):
        s = self.make()
        jid = s.create_job("A: one.\nB: two.")["id"]
        wait_for(s, jid)
        s.episode_path(jid, "wav").write_bytes(b"stale")
        s.retake(jid, 2)
        j = wait_for(s, jid)
        self.assertNotEqual(j["lines"][1]["seed"], 697)
        self.assertEqual(j["lines"][0]["seed"], 697)
        self.assertGreater(sf.info(str(s.episode_path(jid, "wav"))).duration, 1)

    def test_retake_during_render_queues(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.\nB: two.\nA: three.")["id"]
        time.sleep(0.05)
        j = s.retake(jid, 1)
        self.assertEqual(j["lines"][0]["status"], "queued")
        self.assertIsNone(j["episode"])
        gate.set()
        j = wait_for(s, jid)
        self.assertEqual(j["status"], "done")
        self.assertEqual(len(self.engines[0].calls), 4)
        self.assertEqual(self.engines[0].calls[-1]["text"], "one.")

    def test_line_error_continues_then_retake_recovers(self):
        s = self.make()
        jid = s.create_job("A: one.\nB: BOOM.\nA: three.")["id"]
        j = wait_for(s, jid)
        self.assertEqual(j["status"], "error")
        self.assertEqual([l["status"] for l in j["lines"]], ["done", "error", "done"])
        self.assertIn("model fell over", j["lines"][1]["error"])
        self.assertIsNone(s.episode_path(jid, "wav"))
        self.engines[0].calls.clear()
        with s._lock:
            s._jobs[jid].lines[1].text = "fine now."
        s.retake(jid, 2)
        self.assertEqual(wait_for(s, jid)["status"], "done")

    def test_mp3_made_on_request_and_invalidated_by_retake(self):
        if not Path(Studio.DEFAULT_FFMPEG).exists():
            self.skipTest("ffmpeg missing")
        s = self.make()
        jid = s.create_job("A: one.")["id"]
        wait_for(s, jid)
        mp3 = s.episode_path(jid, "mp3")
        self.assertTrue(mp3.is_file() and mp3.stat().st_size > 1000)
        self.assertGreater(mp3.stat().st_size * 8 / 0.5, 150_000)  # 160 kbps, the most MP3 allows at 24 kHz
        s.retake(jid, 1)
        self.assertFalse(mp3.exists())
        wait_for(s, jid)
        self.assertTrue(s.episode_path(jid, "mp3").is_file())

    def test_missing_job_and_line(self):
        s = self.make()
        self.assertIsNone(s.get_job("nope"))
        self.assertIsNone(s.episode_path("nope", "wav"))
        with self.assertRaises(KeyError):
            s.retake("nope", 1)
        jid = s.create_job("A: one.")["id"]
        with self.assertRaises(IndexError):
            s.retake(jid, 5)
        self.assertIsNone(s.line_path(jid, 0))

    def test_episode_none_until_done(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.")["id"]
        self.assertIsNone(s.episode_path(jid, "wav"))
        self.assertIsNone(s.episode_path(jid, "mp3"))
        gate.set()
        wait_for(s, jid)

    def test_episode_join_failure_marks_job_error(self):
        class GarbageEngine(FakeEngine):
            def generate(self, text, output=None, **kw):
                Path(output).write_bytes(b"not a wav")
                return output, 0.5, 0.01
        s = self.make(engine=GarbageEngine())
        j = wait_for(s, s.create_job("A: one.")["id"])
        self.assertEqual(j["status"], "error")
        self.assertIn("episode", j["error"].lower())
        self.assertIsNone(j["episode"])

    def test_cleanup_expires_jobs(self):
        s = self.make(ttl_s=60)
        jid = s.create_job("A: one.")["id"]
        wait_for(s, jid)
        s.cleanup(now=time.time() + 61)
        self.assertIsNone(s.get_job(jid))
        self.assertFalse((self.root / jid).exists())

    def test_lazy_load_and_idle_unload(self):
        s = self.make(idle_unload_s=0.2)
        self.assertEqual(len(self.engines), 0)
        wait_for(s, s.create_job("A: one.")["id"])
        wait_for(s, s.create_job("A: two.")["id"])
        self.assertEqual(len(self.engines), 1)
        time.sleep(0.6)
        self.assertFalse(s.model_loaded)
        wait_for(s, s.create_job("A: three.")["id"])
        self.assertEqual(len(self.engines), 2)

    def test_engine_load_failure_marks_lines_error(self):
        def bad():
            raise RuntimeError("no weights")
        self.studio = Studio(bad, self.root, lambda: VOICES, use_caffeinate=False)
        j = wait_for(self.studio, self.studio.create_job("A: one.")["id"])
        self.assertEqual(j["status"], "error")
        self.assertIn("no weights", j["lines"][0]["error"])

    def test_invalid_voice_or_gap_raises_value_error(self):
        s = self.make()
        with self.assertRaises(ValueError):
            s.create_job("A: hi.", voices={"A": "robot"})
        with self.assertRaises(ValueError):
            s.create_job("hi.", voice="robot")
        with self.assertRaises(ValueError):
            s.create_job("A: hi.", gap_ms=99999)


class DeleteListGapTests(StudioCase):
    # ----- delete / cancel ------------------------------------------------------------

    def test_delete_removes_job_and_files(self):
        s = self.make()
        jid = s.create_job("A: one.")["id"]
        wait_for(s, jid)
        s.delete_job(jid)
        self.assertIsNone(s.get_job(jid))
        self.assertFalse((self.root / jid).exists())
        with self.assertRaises(KeyError):
            s.delete_job(jid)

    def test_delete_while_rendering_skips_the_rest(self):
        gate = threading.Event()
        engine = FakeEngine(gate)
        s = self.make(engine=engine)
        jid = s.create_job("A: one.\nB: two.\nA: three.")["id"]
        end = time.time() + 5
        while s.get_job(jid)["lines"][0]["status"] != "rendering" and time.time() < end:
            time.sleep(0.01)
        s.delete_job(jid)
        self.assertEqual(s.status()["active"], None)
        gate.set()
        end = time.time() + 5
        while s.status()["pending_lines"] and time.time() < end:
            time.sleep(0.01)
        self.assertEqual(s.status()["pending_lines"], 0)
        self.assertEqual([c["text"] for c in engine.calls], ["one."])  # lines 2 and 3 never rendered
        self.assertFalse((self.root / jid).exists())

    def test_queue_cap_refuses_a_job_that_would_overfill_it(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate), max_pending_lines=3)
        first = s.create_job("A: one.\nB: two.")["id"]
        with self.assertRaises(QueueFull) as cm:
            s.create_job("A: three.\nB: four.")
        self.assertIn("2 lines", str(cm.exception))
        self.assertEqual(len(s.list_jobs()), 1)  # the refused job left nothing behind
        s.create_job("A: three.")  # exactly fills it
        s.delete_job(first)  # cancelling frees room straight away, even mid-render
        s.create_job("A: four.\nB: five.")
        gate.set()

    # ----- list -----------------------------------------------------------------------

    def test_list_jobs_empty(self):
        self.assertEqual(self.make().list_jobs(), [])

    def test_list_jobs_newest_first_with_summary(self):
        s = self.make()
        a = s.create_job("Maria: Hello there, this is the first job and it is long enough to cut.")["id"]
        wait_for(s, a)
        b = s.create_job("Just one narrated line.")["id"]
        wait_for(s, b)
        jobs = s.list_jobs()
        self.assertEqual([j["id"] for j in jobs], [b, a])
        self.assertEqual(jobs[0], {
            "id": b, "mode": "narration", "status": "done",
            "created": jobs[0]["created"], "touched": jobs[0]["touched"],
            "progress": {"done": 1, "total": 1}, "title": "Just one narrated line.",
            "episode_duration": 0.5, "error": None})
        self.assertTrue(jobs[1]["title"].startswith("Maria: Hello there"))
        self.assertLessEqual(len(jobs[1]["title"]), 60)
        self.assertTrue(jobs[1]["title"].endswith("…"))

    # ----- per-line gaps --------------------------------------------------------------

    def test_view_shows_gap_after_each_line(self):
        s = self.make()
        j = s.create_job("A: one.\nB: two.")
        self.assertEqual([l["gap_after_ms"] for l in j["lines"]], [350, None])

    def test_set_gap_rejoins_without_rendering(self):
        engine = FakeEngine()
        s = self.make(engine=engine)
        jid = s.create_job("A: one.\nB: two.\nA: three.")["id"]
        before = wait_for(s, jid)["episode"]["duration"]
        calls = len(engine.calls)
        j = s.set_gap(jid, 1, 1350)
        self.assertEqual(j["status"], "done")
        self.assertAlmostEqual(j["episode"]["duration"], before + 1.0, places=3)
        self.assertEqual([l["gap_after_ms"] for l in j["lines"]], [1350, 350, None])
        self.assertEqual(len(engine.calls), calls)
        audio, sr = sf.read(str(s.episode_path(jid, "wav")))
        self.assertAlmostEqual(len(audio) / sr, before + 1.0, places=3)

    def test_set_gap_before_done_is_used_when_the_episode_is_built(self):
        gate = threading.Event()
        s = self.make(engine=FakeEngine(gate))
        jid = s.create_job("A: one.\nB: two.")["id"]
        s.set_gap(jid, 1, 0)
        gate.set()
        self.assertAlmostEqual(wait_for(s, jid)["episode"]["duration"], 1.0, places=3)

    def test_set_gap_moves_captions(self):
        s = self.make()
        jid = s.create_job("A: one.\nB: two.")["id"]
        wait_for(s, jid)
        s.set_gap(jid, 1, 2000)
        self.assertIn("00:00:02,500 -->", s.captions(jid))

    def test_set_gap_invalidates_mp3(self):
        if not Path(Studio.DEFAULT_FFMPEG).exists():
            self.skipTest("ffmpeg missing")
        s = self.make()
        jid = s.create_job("A: one.\nB: two.")["id"]
        wait_for(s, jid)
        mp3 = s.episode_path(jid, "mp3")
        self.assertTrue(mp3.is_file())
        s.set_gap(jid, 1, 900)
        self.assertFalse(mp3.exists())
        self.assertTrue(s.episode_path(jid, "mp3").is_file())

    def test_gap_change_during_mp3_encode_does_not_keep_the_stale_mp3(self):
        slow = self.root / "slow-ffmpeg"
        slow.write_text('#!/bin/sh\nsleep 0.4\nfor last; do :; done\necho stale > "$last"\n')
        slow.chmod(0o755)
        s = self.make(ffmpeg=str(slow))
        jid = s.create_job("A: one.\nB: two.")["id"]
        wait_for(s, jid)
        result = {}
        t = threading.Thread(target=lambda: result.setdefault("mp3", s.episode_path(jid, "mp3")))
        t.start()
        time.sleep(0.15)  # the encode of the old episode is under way
        s.set_gap(jid, 1, 900)
        t.join(5)
        self.assertIsNone(result["mp3"])
        self.assertFalse((self.root / jid / "episode.mp3").exists())

    def test_set_gap_validation(self):
        s = self.make()
        jid = s.create_job("A: one.\nB: two.")["id"]
        with self.assertRaises(KeyError):
            s.set_gap("nope", 1, 500)
        for n in (0, 2, 3):  # line 2 is the last: nothing comes after it
            with self.assertRaises(IndexError):
                s.set_gap(jid, n, 500)
        for ms in (-1, 3001):
            with self.assertRaises(ValueError):
                s.set_gap(jid, 1, ms)


if __name__ == "__main__":
    unittest.main()
