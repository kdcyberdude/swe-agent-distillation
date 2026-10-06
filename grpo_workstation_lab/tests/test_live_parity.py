"""CPU contract checks only; no live serving or learner claim."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
from live_parity_capture import MODEL, parse_response, validate_cases
from qat_policy_parity import compare_selected


class LiveParityContractTest(unittest.TestCase):
    def test_predeclared_contexts_and_selected_ids(self):
        cases = validate_cases({'cases': [
            {'name': 'plain', 'kind': 'ordinary', 'prompt_token_ids': [1, 2], 'max_tokens': 2,
             'origin': {'messages': [{'role': 'user', 'content': 'x'}]}},
            {'name': 'tool', 'kind': 'tool_template', 'prompt_token_ids': [1, 3], 'max_tokens': 2,
             'origin': {'tools': [{'name': 'bash'}]}},
            {'name': 'boundary', 'kind': 'sliding_gt1024', 'prompt_token_ids': [1] * 1025,
             'max_tokens': 2, 'origin': {'source': 'predeclared'}}]})
        self.assertEqual(len(cases), 3)
        request = {'prompt': [1, 2], 'max_tokens': 2}
        response = {'model': MODEL, 'choices': [{'prompt_token_ids': [1, 2], 'token_ids': [3],
                    'logprobs': {'token_logprobs': [None, -0.2, -0.3]}}],
                    'usage': {'prompt_tokens': 2, 'completion_tokens': 1}}
        selected = parse_response(response, request)
        self.assertEqual(selected['selected_output_logprobs'], [-0.3])
        result = compare_selected({'rank': 0, 'rollout_id': 'plain', 'input_ids': [1, 2, 3],
                                   'positions': [1, 2], 'old_logprobs': [-0.2, -0.3]},
                                  [-0.2, -0.31])
        self.assertTrue(result['within_provisional_tolerance'])
        response['choices'][0]['token_ids'] = [4]
        response['choices'][0]['logprobs']['token_logprobs'] = [None, -0.2]
        with self.assertRaises(ValueError):
            parse_response(response, request)


if __name__ == '__main__':
    unittest.main()
