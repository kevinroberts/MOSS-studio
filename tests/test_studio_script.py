import unittest

from studio_script import ScriptError, default_voices, parse_script, refuse_tone_tags


class DialogTests(unittest.TestCase):
    def test_dialog_basic(self):
        s = parse_script("Maria: Hi.\nJames: Hey!")
        self.assertEqual(s.mode, "dialog")
        self.assertEqual(s.speakers, ["Maria", "James"])
        self.assertEqual([(l.n, l.speaker, l.text) for l in s.lines],
                         [(1, "Maria", "Hi."), (2, "James", "Hey!")])

    def test_continuation_joins_previous(self):
        s = parse_script("Maria: So, um...\nwe did it.\nJames: Yes!", mode="dialog")
        self.assertEqual(len(s.lines), 2)
        self.assertEqual(s.lines[0].text, "So, um... we did it.")

    def test_a_tag_after_a_name_is_refused(self):
        with self.assertRaises(ScriptError) as cm:
            parse_script("Maria [angry]: Hi.", mode="dialog")
        self.assertIn("Line 1", str(cm.exception))
        self.assertIn("[angry]", str(cm.exception))
        self.assertIn("no tones", str(cm.exception))

    def test_forced_dialog_with_leading_text_raises(self):
        with self.assertRaises(ScriptError):
            parse_script("hello there\nMaria: Hi.", mode="dialog")

    def test_crlf_and_blank_lines(self):
        s = parse_script("\r\nMaria: Hi.\r\n\r\n\r\nJames: Yo.\r\n")
        self.assertEqual([l.text for l in s.lines], ["Hi.", "Yo."])

    def test_speaker_names_trimmed(self):
        s = parse_script("  Dr. Mia   :  Hello.")
        self.assertEqual(s.lines[0].speaker, "Dr. Mia")


class NarrationTests(unittest.TestCase):
    def test_narration_when_no_speakers(self):
        s = parse_script("Welcome to the demo. This is the dashboard.")
        self.assertEqual(s.mode, "narration")
        self.assertEqual(s.speakers, [])
        self.assertEqual(len(s.lines), 1)
        self.assertIsNone(s.lines[0].speaker)

    def test_narration_chunks_max_three_sentences(self):
        text = " ".join(f"This is sentence {w}." for w in "one two three four five six seven".split())
        s = parse_script(text)
        self.assertEqual([l.text.count(".") for l in s.lines], [3, 3, 1])
        self.assertEqual([l.n for l in s.lines], [1, 2, 3])

    def test_narration_word_cap(self):
        long = " ".join(["word"] * 25) + "."
        s = parse_script(f"{long} {long}")
        self.assertEqual(len(s.lines), 2)

    def test_single_long_sentence_stays_whole(self):
        long = " ".join(["word"] * 60) + "."
        s = parse_script(long)
        self.assertEqual(len(s.lines), 1)

    def test_narration_paragraphs(self):
        s = parse_script("First para. Still first.\n\nSecond para.")
        self.assertEqual([l.paragraph for l in s.lines], [0, 1])

    def test_auto_detects_dialog_only_if_first_line_is_speaker(self):
        s = parse_script("Here is how it works.\nStep 1: click Save.")
        self.assertEqual(s.mode, "narration")

    def test_forced_narration_keeps_colons(self):
        s = parse_script("Step 1: click Save. Then wait.", mode="narration")
        self.assertEqual(s.mode, "narration")
        self.assertEqual(len(s.lines), 1)
        self.assertIn("Step 1:", s.lines[0].text)


class SplittingTests(unittest.TestCase):
    def lines(self, text):
        return [l.text for l in parse_script(text, mode="narration").lines]

    def test_clipped_sentences_stay_with_the_sentence_before(self):
        self.assertEqual(
            self.lines("Why? The doctors say I'm fine. Healthy. Rested. Every spring they plant the same garden."),
            ["Why? The doctors say I'm fine. Healthy. Rested.", "Every spring they plant the same garden."])

    def test_a_long_run_of_clipped_sentences_still_breaks(self):
        lines = self.lines(" ".join(["Yes."] * 120))
        self.assertGreater(len(lines), 1)
        self.assertLessEqual(max(len(l.split()) for l in lines), 50)

    def test_clipped_sentence_may_run_a_little_past_the_word_cap(self):
        long = " ".join(["word"] * 39) + "."
        self.assertEqual(self.lines(f"{long} Rested. Ready."), [f"{long} Rested. Ready."])

    def test_very_long_sentence_splits_at_the_middle_semicolon(self):
        a, b, c = (" ".join([w] * 18) for w in ("alpha", "beta", "gamma"))
        self.assertEqual(self.lines(f"{a}; {b}; {c}."), [f"{a}; {b}.", f"Gamma{c[5:]}."])

    def test_very_long_sentence_without_semicolons_splits_at_a_colon(self):
        a, b = " ".join(["alpha"] * 25), " ".join(["beta"] * 25)
        self.assertEqual(self.lines(f"{a}: {b}."), [f"{a}.", f"Beta{b[4:]}."])

    def test_ordinary_sentence_keeps_its_semicolon(self):
        self.assertEqual(self.lines("I run; they follow."), ["I run; they follow."])

    def test_sentence_ending_in_a_closing_quote_is_a_sentence(self):
        a, b = " ".join(["alpha"] * 25), " ".join(["beta"] * 25)
        self.assertEqual(self.lines(f"‘{a}.’ {b}."), [f"‘{a}.’", f"{b}."])


class AutoModeTests(unittest.TestCase):
    def test_auto_narration_when_only_first_line_has_colon(self):
        s = parse_script("In this demo: we will add a user.\n\nThen click Save. That's it.")
        self.assertEqual(s.mode, "narration")
        self.assertEqual(len(s.lines), 2)

    def test_auto_dialog_requires_every_line_to_be_a_speaker(self):
        s = parse_script("Maria: Hi.\nthis wraps.\nJames: Hey.")
        self.assertEqual(s.mode, "narration")
        s = parse_script("Maria: Hi.\nthis wraps.\nJames: Hey.", mode="dialog")
        self.assertEqual(s.mode, "dialog")

    def test_auto_numbered_steps_are_narration(self):
        s = parse_script("Step 1: open the app.\nStep 2: click Save.")
        self.assertEqual(s.mode, "narration")

    def test_forced_narration_refuses_tagged_speaker_lines(self):
        with self.assertRaises(ScriptError) as cm:
            parse_script("Welcome.\n\nJames [serious]: Hey.", mode="narration")
        msg = str(cm.exception)
        self.assertIn("Line 3", msg)
        self.assertIn("[serious]", msg)

    def test_forced_narration_allows_plain_colons_and_non_tone_brackets(self):
        s = parse_script("Step 1: click Save.\nNote [beta]: this may change.", mode="narration")
        self.assertEqual(s.mode, "narration")

    def test_non_ascii_speaker_names(self):
        s = parse_script("Émile: Hi.\nZoë: Hello.")
        self.assertEqual(s.mode, "dialog")
        self.assertEqual(s.speakers, ["Émile", "Zoë"])


class NoTonesTests(unittest.TestCase):
    def refused(self, text, mode="auto"):
        with self.assertRaises(ScriptError) as cm:
            parse_script(text, mode=mode)
        self.assertIn("no tones", str(cm.exception))
        return str(cm.exception)

    def test_a_tag_at_the_start_of_a_paragraph_is_refused(self):
        msg = self.refused("Intro.\n\n[angry] Stop that.")
        self.assertIn("[angry]", msg)
        self.assertIn("Line 3", msg)

    def test_a_caramel_tone_is_refused_anywhere(self):
        for text in ("[Serious] Back up first.", "Back up. [serious] Now.", "Maria: Hi.\nJames [happy]: Hey!", "[happy]"):
            self.refused(text)

    def test_other_brackets_are_left_alone(self):
        self.assertEqual(parse_script("Press [Enter] to continue.").lines[0].text, "Press [Enter] to continue.")

    def test_one_line_can_be_checked_alone(self):
        refuse_tone_tags("Press [Enter].")
        with self.assertRaisesRegex(ScriptError, "no tones"):
            refuse_tone_tags("[serious] Press.")


class LimitTests(unittest.TestCase):
    def test_too_long_raises(self):
        with self.assertRaises(ScriptError):
            parse_script("a" * 20001)

    def test_too_many_lines_raises(self):
        with self.assertRaises(ScriptError):
            parse_script("\n".join(f"K: line {i}." for i in range(301)))

    def test_empty_raises(self):
        with self.assertRaises(ScriptError):
            parse_script("  \n\n ")

    def test_bad_mode_raises(self):
        with self.assertRaises(ScriptError):
            parse_script("Hi.", mode="opera")


class VoiceTests(unittest.TestCase):
    def test_default_voices_alternate(self):
        self.assertEqual(default_voices(["A", "B", "C"], ("f", "m")), {"A": "f", "B": "m", "C": "f"})


if __name__ == "__main__":
    unittest.main()
