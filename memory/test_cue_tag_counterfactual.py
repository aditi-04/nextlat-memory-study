"""Focused tests for the fresh cue/tag counterfactual evaluator."""
import unittest

import numpy as np
import torch

from memory import task
from memory.cue_tag_counterfactual import (
    _family_summary,
    sample_fresh_batch,
    score_counterfactuals,
)


class CueTagCounterfactualTests(unittest.TestCase):
    def test_family_summary_uses_families_as_independent_units(self):
        values = np.asarray([1.0] * task.GROUP + [0.0] * task.GROUP)
        result = _family_summary(values)
        self.assertEqual(result['mean'], 0.5)
        self.assertEqual(result['families'], 2)
        self.assertEqual(result['family_se'], 0.5)

    def test_sampler_excludes_prior_families_and_keeps_complete_groups(self):
        config = {'num_cues': 4}
        existing, old_keys = task.batch(
            16, 8, torch.Generator().manual_seed(212), split='test', num_cues=4
        )
        del existing
        seq, keys = sample_fresh_batch(
            config, 'test', 8, 64, 313, set(old_keys)
        )
        self.assertEqual(tuple(seq.shape), (64, 17))
        self.assertEqual(len(keys), 8)
        self.assertFalse(set(keys) & set(old_keys))
        for group in seq.reshape(-1, task.GROUP, seq.shape[1]):
            labels = task.labels(group, num_cues=4)
            self.assertEqual(len(set(labels['query_index'])), 1)
            self.assertEqual(
                {(int(labels['cue'][i]), int(labels['nuisance'][i])) for i in range(task.GROUP)},
                {(cue, tag) for cue in range(2) for tag in range(task.TAGS)},
            )

    def test_counterfactual_metrics_detect_tag_invariance_and_cue_sensitivity(self):
        seq, _ = task.batch(
            16, 4, torch.Generator().manual_seed(414), split='test', num_cues=4
        )
        labels = task.labels(seq, num_cues=4)
        p_blue = labels['cue'].astype(float)
        correct = np.ones(len(seq), dtype=bool)
        result = score_counterfactuals(seq, {
            'p_blue': p_blue,
            'native_correct': correct,
            'binary_correct': correct,
        })
        self.assertEqual(result['native_answer_accuracy']['mean'], 1.0)
        self.assertEqual(result['binary_answer_accuracy']['mean'], 1.0)
        self.assertEqual(result['tag_answer_sensitivity']['mean'], 0.0)
        self.assertEqual(result['cue_flip_probability_shift']['mean'], 1.0)
        self.assertEqual(result['cue_flip_success_rate']['mean'], 1.0)

    def test_bad_family_shape_is_rejected(self):
        with self.assertRaises(ValueError):
            _family_summary(np.ones(7))


if __name__ == '__main__':
    unittest.main(verbosity=2)
