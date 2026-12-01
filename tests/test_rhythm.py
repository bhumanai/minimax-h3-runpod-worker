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


if __name__ == '__main__':
    unittest.main()
