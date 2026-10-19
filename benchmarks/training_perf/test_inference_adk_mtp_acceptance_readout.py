import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference_adk_mtp_acceptance_readout import scenario, summarize


def samples(positions=(80, 60, 40, 20)):
    result = []
    for scale in (0, 1, 2):
        metrics = {}
        for rank in range(6):
            for name, value in [('num_drafts', 100), ('num_draft_tokens', 400),
                                ('num_accepted_tokens', sum(positions))]:
                metrics[f'vllm:spec_decode_{name}_total{{engine="{rank}"}}'] = scale * value
            for position, value in enumerate(positions):
                metrics[f'vllm:spec_decode_num_accepted_tokens_per_pos_total{{engine="{rank}",position="{position}"}}'] = scale * value
        result.append(dict(metrics=metrics))
    return result


class AcceptanceTests(unittest.TestCase):
    def test_prefix_survival_and_extra_assistant_cost(self):
        value = summarize(samples())
        self.assertEqual(value['drafts'], 1200)
        self.assertEqual(value['probability_of_accepting_through_position'], [.8, .6, .4, .2])
        estimate = scenario(value, .21)
        self.assertAlmostEqual(estimate['four_draft_round_token_proxy'], 3)
        self.assertAlmostEqual(estimate['eight_draft_round_token_proxy_maximum'], 3.8)
        self.assertAlmostEqual(estimate['conditional_generation_speed_ratio_maximum'], 3.8 / 3 / 1.21)

    def test_full_and_zero_acceptance(self):
        for positions, expected in [((100,) * 4, 9 / 5 / 1.25), ((0,) * 4, 1 / 1.25)]:
            self.assertAlmostEqual(scenario(summarize(samples(positions)), .25)
                ['conditional_generation_speed_ratio_maximum'], expected)

    def test_invalid_counters_fail(self):
        for kind in ('missing', 'ambiguous', 'reset', 'nan', 'fractional', 'total', 'depth'):
            with self.subTest(kind=kind):
                rows = copy.deepcopy(samples())
                key = 'vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="3"}'
                if kind == 'missing': del rows[1]['metrics'][key]
                elif kind == 'ambiguous': rows[1]['metrics'][key.replace('}', ',other="x"}')] = 20
                elif kind == 'reset': rows[-1]['metrics'][key] = 0
                elif kind == 'nan': rows[-1]['metrics'][key] = float('nan')
                elif kind == 'fractional': rows[-1]['metrics'][key] += .5
                elif kind == 'total': rows[-1]['metrics'][key] += 1
                else: rows[-1]['metrics']['vllm:spec_decode_num_draft_tokens_total{engine="0"}'] -= 1
                with self.assertRaises(ValueError): summarize(rows)

    def test_increasing_prefix_survival_fails(self):
        with self.assertRaises(ValueError): summarize(samples((80, 60, 40, 50)))

    def test_missing_native_rank_and_insufficient_samples_fail(self):
        for rows in ([], samples()[:1]):
            with self.assertRaises(ValueError): summarize(rows)
        rows = samples()
        for row in rows:
            row['metrics'] = {k:v for k,v in row['metrics'].items() if 'engine="5"' not in k}
        with self.assertRaises(ValueError): summarize(rows)

    def test_invalid_phase_share_fails(self):
        for share in (-.1, 1.1, float('nan')):
            with self.assertRaises(ValueError): scenario(summarize(samples()), share)
