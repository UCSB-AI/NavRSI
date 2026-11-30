"""Boundary and original native promotion tests, not full engine acceptance."""
from copy import deepcopy
import importlib.util
import unittest

from safety_harness.optional.paretosaddler_bridge import to_native_evaluation


def arguments(purpose='train_before', quality=0.5, cost=1.0):
    return dict(candidate_id='sha256:' + 'a' * 64, case_ids=['search'], search_ids=['search'],
                heldout_ids=['validation', 'test'], repetitions=2, purpose=purpose,
                iteration=1, artifact_dir='private/synthetic', rows=[dict(
                    case_id='search', repetition=i, execution_id=f'{purpose}-{i}', cached=False,
                    score=quality, usd_cost=cost, pricing_id='synthetic-only-usd-fixture',
                    usage_missing=False, input_tokens=10, output_tokens=5,
                    evaluator_fingerprint='synthetic-only', disposition='task_failure') for i in range(2)])


class ParetoBridgeTests(unittest.TestCase):
    def test_rejects_unknown_cost_cache_aliases_and_incomplete_repeats(self):
        bad = []
        for field, value in [('usd_cost', None), ('usd_cost', 0), ('cached', True),
                             ('usage_missing', True), ('disposition', 'execution_error')]:
            args = arguments()
            args['rows'][0][field] = value
            bad.append(args)
        args = arguments()
        args['rows'][1]['execution_id'] = args['rows'][0]['execution_id']
        bad.append(args)
        args = arguments()
        args['rows'].pop()
        bad.append(args)
        for args in bad:
            with self.subTest(args=args), self.assertRaises(ValueError):
                to_native_evaluation(**args)

    def test_rejects_final_partitions_even_for_internal_development(self):
        for purpose in ('test', 'development'):
            args = arguments(purpose)
            args['heldout_ids'] = ['search']
            with self.assertRaises(ValueError):
                to_native_evaluation(**args)

    @unittest.skipUnless(importlib.util.find_spec('autosaddler'), 'Requires pinned original ParetoSaddler')
    def test_original_bootstrap_accepts_cost_gain_and_rejects_quality_loss(self):
        from autosaddler.v2.core.domain import ParetoScreenParameters
        from autosaddler.v2.core.policies import ParetoAcceptance
        native = ParetoAcceptance(ParetoScreenParameters(repetitions=2, draws=1000))
        parent = to_native_evaluation(**arguments())
        cheaper = to_native_evaluation(**arguments('train_after', quality=0.5, cost=0.5))
        self.assertTrue(native.compare(parent, cheaper).accepted)
        worse = to_native_evaluation(**arguments('train_after', quality=0.1, cost=0.5))
        self.assertFalse(native.compare(parent, worse).accepted)


if __name__ == '__main__':
    unittest.main()
