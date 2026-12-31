import unittest

from studio_captions import build_srt, caption_cues, clean_caption

ROW = 42


class CleanTests(unittest.TestCase):
    def test_strip_pauses_and_whitespace(self):
        self.assertEqual(clean_caption("Okay, <p:500>  where   do I...\n start?"), "Okay, where do I... start?")


class CueTests(unittest.TestCase):
    def test_cue_times_follow_durations_and_gaps(self):
        cues = caption_cues([("Maria", "Hi.", 1.0), ("James", "Hey there.", 2.0)], [350])
        self.assertEqual([(c.start, c.end) for c in cues], [(0.0, 1.0), (1.35, 3.35)])

    def test_dialog_speaker_prefix_on_first_cue_only(self):
        long = "This is a fairly long line. " * 6
        cues = caption_cues([("Maria", long, 12.0)], [])
        self.assertGreater(len(cues), 1)
        self.assertTrue(cues[0].text.startswith("Maria: "))
        self.assertFalse(any(c.text.startswith("Maria: ") for c in cues[1:]))

    def test_narration_has_no_prefix(self):
        cues = caption_cues([(None, "Welcome to the demo.", 1.5)], [])
        self.assertEqual(cues[0].text, "Welcome to the demo.")

    def test_long_line_split_with_proportional_timing(self):
        text = "One two three four five six seven eight nine ten. " * 4
        cues = caption_cues([(None, text, 10.0)], [])
        self.assertGreater(len(cues), 1)
        self.assertAlmostEqual(cues[0].start, 0.0)
        self.assertAlmostEqual(cues[-1].end, 10.0)
        for a, b in zip(cues, cues[1:]):
            self.assertAlmostEqual(a.end, b.start)
        for c in cues:
            rows = c.text.split("\n")
            self.assertLessEqual(len(rows), 2)
            self.assertTrue(all(len(r) <= ROW for r in rows), rows)
            self.assertLessEqual(c.end - c.start, 7.0 + 1e-9)

    def test_short_line_stays_one_cue_wrapped(self):
        cues = caption_cues([(None, "Click the blue button in the top corner to begin the import.", 3.0)], [])
        self.assertEqual(len(cues), 1)
        self.assertEqual(len(cues[0].text.split("\n")), 2)

    def test_empty_after_cleaning_skipped(self):
        cues = caption_cues([("A", "<p:900>", 0.9), ("B", "Hi.", 1.0)], [300])
        self.assertEqual(len(cues), 1)
        self.assertAlmostEqual(cues[0].start, 1.2)

    def test_gaps_must_match(self):
        with self.assertRaises(ValueError):
            caption_cues([(None, "a.", 1.0)], [100])


class SrtTests(unittest.TestCase):
    def test_srt_format(self):
        srt = build_srt(caption_cues([("Maria", "Hi.", 1.0), ("James", "Hey.", 62.5)], [350]))
        self.assertEqual(srt.split("\n\n")[0], "1\n00:00:00,000 --> 00:00:01,000\nMaria: Hi.")
        self.assertIn("2\n00:00:01,350 --> 00:01:03,850\nJames: Hey.", srt)
        self.assertTrue(srt.endswith("\n"))

    def test_srt_hours(self):
        srt = build_srt(caption_cues([(None, "a.", 3725.5)], []))
        self.assertIn("--> 01:02:05,500", srt)


if __name__ == "__main__":
    unittest.main()
