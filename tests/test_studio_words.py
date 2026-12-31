import unittest

from studio_words import describe_problems, word_problems


class WordProblemTests(unittest.TestCase):
    def ok(self, expected, heard):
        self.assertEqual(word_problems(expected, heard), [])

    def test_titles_and_their_short_forms_are_the_same_word(self):
        self.assertEqual(word_problems("Doctor Packard met Mister Rees.", "Dr. Packard met Mr. Rees."), [])
        self.assertEqual(word_problems("Any questions, Miz Rees?", "Any questions, Ms. Rees?"), [])
        self.assertEqual(word_problems("Missus Dalloway left.", "Mrs. Dalloway left."), [])

    def test_same_words_ignoring_case_and_punctuation(self):
        self.ok("Why? The doctors say I'm fine.", "why the doctors say I’m fine")

    def test_pause_tags_are_not_words(self):
        self.ok("Wait <p:500> okay.", "Wait, okay.")

    def test_babble_before_the_line(self):
        self.assertEqual(word_problems("The train was late again.", "I'm the hero glove of bread. The train was late again."),
                         [("", "i'm the hero glove of bread")])

    def test_garbled_word(self):
        self.assertEqual(word_problems("Dependable. The old boat still floats.",
                                       "You debatable. The old boat still floats."),
                         [("dependable", "you debatable")])

    def test_dropped_words(self):
        self.assertEqual(word_problems("Put the gun down and walk away.", "Put the gun down."), [("and walk away", "")])

    def test_nothing_heard(self):
        self.assertEqual(word_problems("Hello there.", ""), [("hello there", "")])

    def test_british_and_american_spelling(self):
        self.ok("The theatre is ninety metres from the grey harbour.", "The theater is ninety meters from the gray harbor.")

    def test_more_spellings_of_the_same_word(self):
        for expected, heard in (
                ("kilometres", "kilometers"), ("centre's", "center's"), ("centred", "centered"),
                ("materialising", "materializing"), ("rationalisation", "rationalization"), ("analyse", "analyze"),
                ("recognisable", "recognizable"),
                ("unfavourable", "unfavorable"), ("travelling", "traveling"), ("levelled", "leveled"),
                ("judgement", "judgment"), ("storey's", "story's"), ("anaesthesia", "anesthesia"), ("defence", "defense"),
                ("catalogue", "catalog"), ("programme", "program"), ("practise", "practice"), ("sceptical", "skeptical"),
                ("Alison", "Allison"), ("Pria", "Priya"), ("Hazzard", "hazard"), ("must have", "must've"),
                ("detector's", "detector is"), ("north-east", "northeast")):
            with self.subTest(expected):
                self.ok(f"Then {expected} again.", f"Then {heard} again.")

    def test_small_endings_are_too_quiet_to_tell(self):
        for expected, heard in (("measure", "measures"), ("climb", "climbed"), ("liked", "like"), ("mothers", "mother's"),
                                ("witness", "witnessed"), ("worlds", "world"), ("succeed", "succeeds")):
            with self.subTest(expected):
                self.ok(f"They {expected} it.", f"They {heard} it.")

    def test_another_word_with_similar_letters(self):
        for expected, heard in (
                ("diary", "dairy"), ("cause", "because"), ("replace", "place"), ("electronic", "electric"),
                ("transmission", "transition"), ("toting", "towing"), ("optical", "topical"), ("machines", "mabines"),
                ("wardrobe", "wardobe"), ("bitumen", "bit human"), ("good", "god"), ("amoral", "immoral"), ("asked", "ask"), ("cannot", "can now")):
            with self.subTest(expected):
                self.assertEqual(word_problems(f"Then {expected} again.", f"Then {heard} again."),
                                 [(expected, heard)])

    def test_a_tiny_word_next_to_a_spelling(self):
        self.ok("An unfavourable in every way.", "An unfavorable and every way.")

    def test_a_swap_next_to_a_spelling(self):
        self.assertEqual(word_problems("The Hazzard Brothers.", "The hazard bruvvers."),
                         [("hazzard brothers", "hazard bruvvers")])

    def test_joined_and_hyphenated_words(self):
        self.ok("The brightly-lit shopfronts of Leetown.", "The brightly lit shop fronts of Lee Town.")
        self.ok("A soulless automaton.", "A soul less automaton.")

    def test_whisper_writes_numbers_as_digits(self):
        self.ok("Flight six thirty-one.", "Flight 631.")
        self.ok("About forty percent of twenty twenty-six.", "About 40% of 2026.")
        self.ok("Seven oh three. Seven oh nine.", "703, 709.")
        self.ok("The jazz of the roaring twenties.", "The jazz of the roaring 20s.")

    def test_dates_and_saints(self):
        self.ok("From the fourteenth of March, or the twenty-first if it rains.", "From the 14th of March, or the 21st if it rains.")
        self.ok("The rose garden at Saint Martin's.", "The rose garden at St. Martin's.")

    def test_number_next_to_another_spelling(self):
        self.ok("About four hundred metres ahead.", "About 400 meters ahead.")
        self.assertEqual(word_problems("About four hundred metres ahead.", "About 400 beats ahead."),
                         [("four hundred metres", "400 beats")])

    def test_number_words_do_not_hide_other_words(self):
        self.assertEqual(word_problems("She was nineteen, tired and trained.", "She was 19 where jay brained."),
                         [("nineteen tired and trained", "19 where jay brained")])

    def test_spelled_out_letters(self):
        self.ok("Turn left on Ess at four ay em.", "Turn left on S at four AM.")

    def test_small_function_words_are_noise(self):
        self.ok("A bar in the city.", "The bar and the city.")
        self.ok("A bar in the city.", "A bar in city.")
        self.assertEqual(word_problems("I am not going.", "I am going."), [("not", "")])

    def test_an_extra_word_counts_however_small(self):
        for expected, heard, extra in (
                ("Yes.", "Yes. Yes.", "yes"), ("Yes.", "Yes. Mmm.", "mmm"), ("Yes.", "Oh. Yes.", "oh"),
                ("The kettle has boiled.", "The kettle has boiled. So.", "so"),
                ("Room five.", "Room 5. So.", "5 so")):
            with self.subTest(heard):
                problems = word_problems(expected, heard)
                self.assertEqual([p[1] for p in problems], [extra])

    def test_text_without_words(self):
        self.ok("...", "")


class DescribeTests(unittest.TestCase):
    def test_wrong_dropped_and_extra(self):
        self.assertEqual(describe_problems([("dependable", "you debatable")]),
                         "heard “you debatable” instead of “dependable”")
        self.assertEqual(describe_problems([("and walk away", "")]), "“and walk away” is missing")
        self.assertEqual(describe_problems([("", "hero glove")]), "extra words “hero glove”")

    def test_only_the_worst_two_are_listed(self):
        text = describe_problems([("one", "won't"), ("dependable", "you debatable"), ("", "hero glove of bread")])
        self.assertEqual(text, "extra words “hero glove of bread”; heard “you debatable” instead of “dependable”; and 1 more")


if __name__ == "__main__":
    unittest.main()
