from dataclasses import replace
from math import log
import unittest
from batch_cadence.assignment import Assignment
from batch_cadence.calibration import brier
from batch_cadence.cross_entropy import cross_entropy
from batch_cadence.decorrelation import decorrelate
from batch_cadence.dice import dice
from batch_cadence.distillation import distill
from batch_cadence.examples import Example
from batch_cadence.expert_balance import balance
from batch_cadence.focal import focal
from batch_cadence.gradcheck import directional_difference
from batch_cadence.metric_loss import Pair, cosine_loss
from batch_cadence.quantiles import QuantileRow, quantile_loss
from batch_cadence.rank_examples import RankingRow
from batch_cadence.ranking import rank_pairs
from batch_cadence.token_frame import TokenRow
from batch_cadence.token_loss import token_loss


class Objectives(unittest.TestCase):
    def check_weighted(self, objective, rows):
        loss, grads = objective({'a': rows[:1], 'c': [], 'b': rows[1:]})
        whole, joined = objective({'all': tuple(reversed(rows))})
        self.assertAlmostEqual(loss, whole, places=12)
        for key, values in (grads['a'] | grads['b']).items():
            for expected, value in zip(joined['all'][key], values, strict=True):
                self.assertAlmostEqual(expected, value, places=12)

        def evaluate(scores):
            return objective({'a': [replace(rows[0], scores=scores)], 'b': rows[1:]})[0]

        for j, derivative in enumerate(grads['a'][rows[0].key]):
            vector = tuple(int(i == j) for i in range(len(rows[0].scores)))
            self.assertAlmostEqual(derivative, directional_difference(evaluate, rows[0].scores, vector), places=7)

    def test_cross_entropy(self):
        rows = [Example('a', (0.3, -1, 0.7), 0, 2), Example('b', (1002, 999, 1000), 1)]
        self.check_weighted(lambda s: cross_entropy(s, 0.15), rows)
        self.assertEqual(cross_entropy({'a': [Example('a', (0, 2), 1, 0)]}), (0, {'a': {'a': (0, 0)}}))

    def test_focal(self):
        self.check_weighted(focal, [Example('a', (0.5,), 1, 4), Example('b', (-2,), 0)])
        self.assertEqual(focal({'a': [Example('a', (1000,), 1)]}), (0, {'a': {'a': (0,)}}))

    def test_distillation(self):
        teachers = {'a': (0.8, -0.6), 'b': (6000, 6004)}
        self.check_weighted(lambda s: distill(s, teachers, 2),
                            [Example('b', (1, 3), 0), Example('a', (0.6, -0.5), 1, 3)])

    def test_dice(self):
        def estimate(value):
            return dice({'a': [(value, 1), (float('nan'), None)], 'b': [(0.2, 0)]})
        loss, grads = estimate(0.7)
        self.assertAlmostEqual(loss, dice({'all': [(0.2, 0), (0.7, 1)]})[0])
        self.assertAlmostEqual(grads['a'][0], (estimate(.70001)[0] - estimate(.69999)[0]) / .00002)
        self.assertEqual(grads['a'][1], 0)

    def test_decorrelation(self):
        def estimate(x):
            return decorrelate({'a': [(x, 3.0, 2), (2, -1, 0.5)], 'b': [(5, 2, 1), (6, 7, 4)]})
        loss, gradients = estimate(1.0)
        self.assertAlmostEqual(loss, decorrelate({'whole': [(5, 2, 1), (1, 3, 2), (2, -1, 0.5), (6, 7, 4)]})[0])
        self.assertAlmostEqual(gradients['a'][0][0], (estimate(1.00001)[0] - estimate(.99999)[0]) / .00002)

    def test_rank_pairs(self):
        good, bad = RankingRow('a', 'q', 2, 1), RankingRow('b', 'q', 1, 1)
        tie = RankingRow('c', 'different', 0, 100)
        loss, g = rank_pairs({'a': [bad, tie], 'b': [good]})
        self.assertAlmostEqual(loss, log(2))
        self.assertEqual(g, {'a': {'b': 0.5, 'c': 0.0}, 'b': {'a': -0.5}})

    def test_tokens(self):
        a = TokenRow('a', ((0, 0), (float('nan'), 0), (0, 0)), (1, None, 0))
        b = TokenRow('b', ((1, 1),), (0,))
        loss, count, g = token_loss({'b': [b], 'a': [a]})
        self.assertAlmostEqual(loss, log(2))
        self.assertEqual((count, g['a']['a'][1]), (3, (0, 0)))
        self.assertAlmostEqual(g['b']['b'][0][0], -1 / 6)

    def test_expert_balance(self):
        a = Assignment('a', (.3, .7), 1)
        b = Assignment('b', (.3, .7), 1)
        loss, g = balance({'a': [a], 'b': [b]}, 2)
        self.assertAlmostEqual(loss, 1.4)
        self.assertEqual(g['a']['a'], (0, 1))

    def test_quantile(self):
        self.check_weighted(lambda s: quantile_loss(s, (.1, .9)),
                            [QuantileRow('a', (.1, 1.1), .6), QuantileRow('b', (-1, 0), 3, 2)])

    def test_brier(self):
        self.check_weighted(brier, [Example('a', (.6, -1, .4), 1), Example('b', (1, 2, 0), 2, 3)])

    def test_pairs(self):
        positive = Pair('a', (1, 0), (0, 1), True)
        negative = Pair('b', (2, 0), (-1, 0), False)
        loss, g = cosine_loss({'b': [negative], 'a': [positive]})
        self.assertEqual(loss, 0.5)
        self.assertEqual(g['a']['a'], (0, -.5, -.5, 0))
        self.assertEqual(g['b']['b'], (0, 0, 0, 0))

    def test_duplicate_id(self):
        a = Example('dup', (0, 1), 1)
        with self.assertRaisesRegex(ValueError, 'duplicate sample'):
            cross_entropy({'a': [a], 'b': [a]})
