import unittest

import numpy as np

from swap import rhythm
from swap.rhythm import Phrase, Word


def words(spec):
    return [Word(t, s, e) for t, s, e in spec]


class RhythmTest(unittest.TestCase):
    def test_syllables(self):
        self.assertEqual(rhythm.syllables('BHuman did.'), 4)
        self.assertEqual(rhythm.syllables("Here's how it works."), 4)
        self.assertEqual(rhythm.syllables('selling'), 2)
        self.assertGreaterEqual(rhythm.syllables('$97'), 4)

    def test_talking_counts_held_open_mouths_and_fills_short_gaps(self):
        closed, open_ = [0.005] * 30, [0.06] * 30
        o = np.array(closed + open_ + [0.006] * 5 + open_ + closed, np.float32)   # a 5-frame dip inside talking
        t = rhythm.talking(o)
        self.assertFalse(t[:20].any())                    # closed, still mouth: not talking
        self.assertTrue(t[35:55].all())                   # held open: talking
        self.assertTrue(t[60:65].all())                   # short dip filled
        self.assertFalse(t[-15:].any())

    def test_phrases_break_on_punctuation_and_mark_on_camera(self):
        ws = words([('I', 0.0, 0.2), ('did.', 0.2, 0.6), ('This', 1.0, 1.2), ('guy', 1.2, 1.5), ('sells,', 1.5, 2.0)])
        talk = np.array([False] * 27 + [True] * 40)       # visibly talking from 0.9 s
        on = np.ones(250, bool)
        ph = rhythm.phrases_of(ws, talk, on, 0.0)
        self.assertEqual([p.text for p in ph], ['I did.', 'This guy sells,'])
        self.assertEqual([p.on_camera for p in ph], [False, True])

    def test_window_starts_where_they_talk_and_fits(self):
        def ph(t, s, e, cam):
            p = Phrase([Word(t, s, e, cam)]); return p
        phrases = [ph('voiceover.', 0.0, 2.7, False), ph('one.', 2.7, 4.5, True), ph('two.', 4.7, 5.6, True),
                   ph('three,', 5.7, 6.5, True), ph('four is long.', 6.6, 10.6, True)]
        w0, w1, chosen = rhythm.pick_window(phrases, 5.1)
        self.assertEqual([c.text for c in chosen], ['one.', 'two.', 'three,'])
        self.assertAlmostEqual(w0, 2.58, places=2)
        self.assertLessEqual(w1 - w0, 5.1)
        _, _, later = rhythm.pick_window(phrases, 5.1, after=6.0)
        self.assertEqual([c.text for c in later], ['four is long.'])
        with self.assertRaises(RuntimeError):
            rhythm.pick_window([ph('x.', 0, 1, False)], 5.1)

    def test_timing_match_punishes_talking_over_a_silent_face(self):
        talk = np.array([False] * 75 + [True] * 75)              # silent 0-2.5 s, talking 2.5-5 s (30 fps)
        early = np.zeros(500, bool); early[:440] = True           # new voice from 0 s (the old way)
        fitted = np.zeros(500, bool); fitted[260:480] = True      # new voice only while they talk
        self.assertLess(rhythm.timing_match(early, talk, 0.0)['talk_overlap'], 0.6)
        good = rhythm.timing_match(fitted, talk, 0.0)
        self.assertEqual(good['talk_overlap'], 1.0)
        self.assertTrue(good['passes'])

    def test_line_spans_from_character_timestamps(self):
        text = 'Hi there. Bye.'
        al = {'characters': list(text),
              'character_start_times_seconds': [i * 0.1 for i in range(len(text))],
              'character_end_times_seconds': [i * 0.1 + 0.1 for i in range(len(text))]}
        spans = rhythm.line_spans(['Hi there.', 'Bye.'], al)
        self.assertAlmostEqual(spans[0][0], 0.0); self.assertAlmostEqual(spans[0][1], 0.9)
        self.assertAlmostEqual(spans[1][0], 1.0); self.assertAlmostEqual(spans[1][1], 1.4)


class VoiceFirstTest(unittest.TestCase):
    def on_with_pauses(self, total, pauses):
        on = np.ones(int(total / 0.01), bool)
        for a, b in pauses:
            on[int(a / 0.01):int(b / 0.01)] = False
        return on

    def test_cuts_land_in_real_pauses_and_pieces_fit_a_window(self):
        ws = words([('So', 0.0, 0.4), ('welcome.', 0.4, 1.5), ('I', 2.0, 2.2), ('paint', 2.2, 2.8), ('oils.', 2.8, 4.0),
                    ('Prints', 4.2, 4.8), ('are', 4.8, 5.0), ('up.', 5.0, 6.0)])
        on = self.on_with_pauses(7.0, [(1.5, 2.0), (4.0, 4.2)])     # a 0.5 s pause and a short 0.2 s one
        pieces = rhythm.voice_groups(ws, on, 0.0, 6.0, max_group=5.1)
        self.assertEqual(len(pieces), 2)
        self.assertTrue(1.5 <= pieces[0][1] <= 2.0)                    # the cut is inside the long pause
        self.assertEqual(pieces[0][0], 0.0); self.assertEqual(pieces[-1][1], 6.0)

    def test_a_long_piece_is_split_at_its_longest_short_pause(self):
        ws = words([('a', 0.0, 2.9), ('b.', 3.05, 6.0), ('c', 6.12, 9.0)])
        on = self.on_with_pauses(10.0, [(2.9, 3.05), (6.0, 6.12)])
        pieces = rhythm.voice_groups(ws, on, 0.0, 9.0, max_group=5.1)
        self.assertTrue(all(b - a <= 5.1 for a, b in pieces))

    def test_no_pause_and_too_long_fails_clearly(self):
        ws = words([('a', 0.0, 3.0), ('b', 3.0, 7.0)])
        with self.assertRaises(RuntimeError):
            rhythm.voice_groups(ws, np.ones(800, bool), 0.0, 7.0, max_group=5.1)


if __name__ == '__main__':
    unittest.main()
