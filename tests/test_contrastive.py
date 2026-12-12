from dataclasses import replace
import math
import unittest

from batch_cadence.contrastive import supervised_contrastive
from batch_cadence.contrastive_rows import ContrastiveRow, normalize_rows


def dense_reference(rows, temperature):
    units = []
    for row in rows:
        norm = math.sqrt(sum(x * x for x in row.embedding))
        units.append([x / norm for x in row.embedding])
    objective = weighted = 0.0
    for i, row in enumerate(rows):
        logits = {j: sum(a * b for a, b in zip(units[i], units[j])) / temperature
                  for j in range(len(rows)) if j != i}
        positives = [j for j in logits if rows[j].label == row.label]
        if positives and row.weight:
            log_partition = math.log(sum(math.exp(x) for x in logits.values()))
            objective += row.weight * (log_partition - sum(logits[j] for j in positives) / len(positives))
            weighted += row.weight
    return objective / weighted if weighted else 0.0


class ContrastiveTests(unittest.TestCase):
    rows = [ContrastiveRow('a', 'x', (1., 2., 3.), 2.),
            ContrastiveRow('b', 'x', (-1., 3., 1.)),
            ContrastiveRow('c', 'x', (2., 1., 1.), 0.),
            ContrastiveRow('d', 'y', (0., 1., -1.), 4.)]

    def test_loss_and_all_roles_against_independent_reference(self):
        rows = self.rows
        temperature = 0.37
        loss, gradients = supervised_contrastive({'a': rows[:1], 'b': rows[1:]},
                                                  temperature=temperature, block_size=2)
        self.assertAlmostEqual(loss, dense_reference(rows, temperature), places=13)
        step = 1e-5
        for i, row in enumerate(rows):
            for d in range(len(row.embedding)):
                perturbations = []
                for sign in (-1, 1):
                    changed = list(row.embedding)
                    changed[d] += sign * step
                    perturbed = list(rows)
                    perturbed[i] = replace(row, embedding=tuple(changed))
                    perturbations.append(dense_reference(perturbed, temperature))
                actual = gradients['b' if i else 'a'][row.key][d]
                self.assertAlmostEqual(actual, (perturbations[1] - perturbations[0]) / (2 * step), places=8)

    def test_repartition_and_block_width_at_low_temperature(self):
        rows = self.rows
        baseline, grad = supervised_contrastive({'all': rows}, temperature=1e-12, block_size=1)
        for block_size in (2, 3, 17):
            loss, result = supervised_contrastive({'left': rows[1::2], 'right': rows[::2]},
                                                  temperature=1e-12, block_size=block_size)
            self.assertTrue(math.isfinite(loss) and math.isclose(baseline, loss, rel_tol=1e-14))
            for key, vector in (result['left'] | result['right']).items():
                for a, b in zip(vector, grad['all'][key]):
                    self.assertTrue(math.isclose(a, b, rel_tol=1e-13, abs_tol=1e-5))

    def test_zero_active_anchors_still_return_owned_zero_vectors(self):
        rows = [self.rows[0], self.rows[-1]]
        self.assertEqual(supervised_contrastive({'a': rows}),
                         (0., {'a': {row.key: (0., 0., 0.) for row in rows}}))
        self.assertEqual(supervised_contrastive({}), (0., {}))

    def test_extreme_embedding_scale_keeps_cosine_scores(self):
        rows = [ContrastiveRow('a', 'x', (1., 1.)), ContrastiveRow('b', 'x', (1., 1.)),
                ContrastiveRow('c', 'y', (-1., -1.))]
        loss, _ = supervised_contrastive({'a': rows})
        for scale in (5e-324, 1.7e308):
            scaled = [replace(row, embedding=tuple(scale * x for x in row.embedding)) for row in rows]
            if scale < 1:
                self.assertEqual([row.unit for row in normalize_rows({'a': scaled})],
                                 [row.unit for row in normalize_rows({'a': rows})])
            else:
                self.assertEqual(supervised_contrastive({'a': scaled})[0], loss)

    def test_reject_duplicate_key_and_zero_norm(self):
        with self.assertRaises(ValueError):
            supervised_contrastive({'a': self.rows, 'b': self.rows})
        with self.assertRaises(ValueError):
            supervised_contrastive({'a': [ContrastiveRow('a', 'a', (0.,))]})
