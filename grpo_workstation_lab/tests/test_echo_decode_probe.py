"""CPU checks for the frozen Q0ECHO request and score position."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from echo_decode_probe import (FROZEN_Y_ID, compare_scores,
                               compare_source_identity, completion_request, frozen_prompt)
from live_parity_capture import parse_response
from server_identity import MODEL


class EchoDecodeProbeTest(unittest.TestCase):
    def test_source_identity_change_fails_closed(self):
        identity = {'process': {'pid': 42, 'start_ticks': 5},
                    'source_sha256': 'a' * 64,
                    'models_response': {'data': [{'id': MODEL, 'created': 1,
                                                  'permission': [{'id': 'one'}]}]}}
        later = {'process': dict(identity['process']),
                 'source_sha256': identity['source_sha256'],
                 'models_response': {'data': [{'id': MODEL, 'created': 2,
                                               'permission': [{'id': 'two'}]}]}}
        compare_source_identity(identity, later)
        later['process']['start_ticks'] = 6
        with self.assertRaises(ValueError):
            compare_source_identity(identity, later)

    def test_frozen_prompt_and_request(self):
        cases = Path(__file__).resolve().parents[1] / 'experiments/Q0S2/predeclared_cases.json'
        ids = frozen_prompt(cases)
        self.assertEqual(len(ids), 2048)
        a = completion_request(ids)
        b = completion_request([*ids, FROZEN_Y_ID])
        self.assertEqual(a['prompt'], ids)
        self.assertEqual(b['prompt'][2048], 100)
        self.assertEqual(a['max_tokens'], 1)
        self.assertEqual(a['temperature'], 1.0)
        self.assertTrue(a['echo'])

    def test_decode_echo_index_and_exact_ids(self):
        p = [7, 8]
        a = completion_request(p)
        b = completion_request([*p, 100])
        first = parse_response({'model': MODEL, 'choices': [{
            'prompt_token_ids': p, 'token_ids': [100],
            'logprobs': {'token_logprobs': [None, -1.0, -4.0]}}],
            'usage': {'prompt_tokens': 2, 'completion_tokens': 1}}, a)
        second = parse_response({'model': MODEL, 'choices': [{
            'prompt_token_ids': [*p, 100], 'token_ids': [9],
            'logprobs': {'token_logprobs': [None, -1.0, -4.1, -2.0]}}],
            'usage': {'prompt_tokens': 3, 'completion_tokens': 1}}, b)
        result = compare_scores(p, first, second)
        self.assertEqual(result['echo_prompt_position_zero_based'], 2)
        self.assertAlmostEqual(result['absolute_difference_nat'], 0.1)
        second['prompt_token_ids'][-1] = 101
        with self.assertRaises(ValueError):
            compare_scores(p, first, second)
        second['prompt_token_ids'][-1] = 100
        first['output_token_ids'][0] = 101
        with self.assertRaises(ValueError):
            compare_scores(p, first, second)


if __name__ == '__main__':
    unittest.main()
