import unittest

import numpy as np

from studio_sounds import silenced, stray_candidates

SR = 48000


def sound(length, *spans, level=0.2):
    """Near-silence of `length` seconds with a tone in each (start, end) or (start, end, level) span."""
    t = np.arange(int(length * SR)) / SR
    a = 1e-4 * np.sin(2 * np.pi * 90 * t)
    for start, end, *own in spans:
        i, j = int(start * SR), int(end * SR)
        a[i:j] = (own[0] if own else level) * np.sin(2 * np.pi * 220 * t[i:j])
    return a.astype(np.float32)


class CandidateTests(unittest.TestCase):
    TEXT = "We say yes."
    WORDS = [["We", 1.0, 1.4], ["say", 1.4, 1.8], ["yes.", 1.8, 2.3]]

    def find(self, *extra, text=TEXT, words=WORDS, length=4):
        return [(round(a, 1), round(b, 1)) for a, b in
                stray_candidates(sound(length, (1.0, 2.3), *extra), SR, words, text)]

    def test_a_clean_line_has_none(self):
        self.assertEqual(self.find(), [])

    def test_a_false_start(self):
        self.assertEqual(self.find((0.0, 0.5)), [(0.0, 0.5)])

    def test_an_um_after_the_last_word(self):
        self.assertEqual(self.find((2.8, 3.3)), [(2.8, 3.3)])

    def test_an_um_between_words(self):
        words = [["We", 1.0, 1.4], ["say", 1.4, 2.3], ["yes.", 3.4, 3.9]]
        self.assertEqual(self.find((2.6, 3.0), (3.4, 3.9), words=words), [(2.6, 3.0)])

    def test_a_short_blip_counts_only_before_the_first_word(self):
        # After a word it is usually the end of that word: the s in "box", the t in "scientist".
        self.assertEqual(self.find((0.3, 0.5), (2.6, 2.8)), [(0.3, 0.5)])

    def test_a_sound_that_runs_on_from_a_word_belongs_to_it(self):
        self.assertEqual(self.find((2.32, 2.9)), [])

    def test_quiet_sounds_are_breaths(self):
        self.assertEqual(self.find((2.8, 3.3, 0.02)), [])

    def test_none_when_a_word_of_the_script_was_not_heard(self):
        # The sound may well be that word: listeners often miss a last "But...".
        self.assertEqual(self.find((2.8, 3.3), text="We say yes. But..."), [])

    def test_digits_for_a_number_word_are_not_a_missing_word(self):
        words = [["We", 1.0, 1.4], ["say", 1.4, 1.8], ["2.", 1.8, 2.3]]
        self.assertEqual(self.find((2.8, 3.3), text="We say two.", words=words), [(2.8, 3.3)])

    def test_nothing_to_go_by(self):
        self.assertEqual(self.find((2.8, 3.3), words=[]), [])
        self.assertEqual(stray_candidates(np.zeros(0, np.float32), SR, self.WORDS, self.TEXT), [])
        self.assertEqual(stray_candidates(np.zeros(SR, np.float32), SR, self.WORDS, self.TEXT), [])


class SilencedTests(unittest.TestCase):
    def test_only_the_span_is_silenced_and_the_length_stays(self):
        a = sound(3, (0.0, 3.0))
        b = silenced(a, SR, (1.0, 2.0))
        self.assertEqual(len(b), len(a))
        self.assertEqual(np.abs(b[int(1.0 * SR):int(2.0 * SR)]).max(), 0)
        self.assertTrue(np.array_equal(b[:int(0.9 * SR)], a[:int(0.9 * SR)]))
        self.assertGreater(np.abs(a[int(1.2 * SR):int(1.8 * SR)]).max(), 0.1)


if __name__ == "__main__":
    unittest.main()
