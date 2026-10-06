"""Focused check of the actual runner's stripped compactor request shape."""
import sys
from pathlib import Path
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import real5_capture_runner_v1 as runner


class CaptureRequestTests(unittest.TestCase):
    def test_actor_is_preserved_and_compactor_gains_neutral_density(self):
        actor = {'model': runner.MODEL, 'logprobs': True, 'top_logprobs': 0,
            'temperature': 1, 'top_p': 1, 'seed': 2026092900, 'max_tokens': 2048,
            'extra_body': {'return_token_ids': True, 'return_tokens_as_token_ids': True, 'top_k': 0}}
        admitted, role = runner.capture_request(actor)
        self.assertIs(admitted, actor)
        self.assertEqual(role, 'agent')
        # Same removal and replacement performed by benchmarks/run_one.py.
        summary = {key: value for key, value in actor.items()
            if key not in ('max_tokens', 'logprobs', 'top_logprobs', 'extra_body')}
        summary.update(max_tokens=1024, extra_body={'chat_template_kwargs': {'enable_thinking': False}})
        admitted, role = runner.capture_request(summary)
        self.assertEqual(role, 'frozen_compactor')
        self.assertNotIn('logprobs', summary)
        self.assertTrue(admitted['logprobs'])
        self.assertEqual(admitted['top_logprobs'], 0)
        self.assertEqual(admitted['extra_body']['top_k'], 0)
        self.assertEqual(admitted['extra_body']['chat_template_kwargs'], {'enable_thinking': False})
        for key in ('temperature', 'top_p', 'seed', 'max_tokens'):
            self.assertEqual(admitted[key], summary[key])

    def test_unknown_missing_density_is_rejected(self):
        request = {'model': runner.MODEL, 'temperature': 1, 'top_p': 1,
            'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
        for bad in ({**request, 'temperature': .5}, {**request, 'top_p': .95},
                {**request, 'logprobs': False}, {**request, 'extra_body': {}},
                {**request, 'model': 'different/model'}):
            with self.assertRaises(ValueError):
                runner.capture_request(bad)

    def test_original_strict_tap_rejects_stripped_summary_and_admits_wrapper(self):
        import vllm30_v2_capture_tap_v2 as tap
        summary = {'model': runner.MODEL, 'temperature': 1, 'top_p': 1,
            'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
        admitted, role = runner.capture_request(summary)
        self.assertEqual(role, 'frozen_compactor')
        def request(body):
            params = SimpleNamespace(n=1, logprobs=0 if body.get('logprobs') else None,
                temperature=body['temperature'], top_p=body['top_p'],
                top_k=body['extra_body'].get('top_k', 20), min_p=0., presence_penalty=0.,
                frequency_penalty=0., repetition_penalty=1.)
            return SimpleNamespace(req_id='external-compactor', sampling_params=params,
                prompt_token_ids=[2, 3, 4])
        live = SimpleNamespace(is_last_pp_rank=True)
        with self.assertRaisesRegex(ValueError, 'neutral one-choice logprob'):
            tap.register(live, request(summary))
        tap.register(live, request(admitted))
        self.assertEqual(live._grpo_v2_requests['external-compactor']['requested']['top_k'], 0)
        self.assertEqual(live._grpo_v2_requests['external-compactor']['prompt_token_count'], 3)


if __name__ == '__main__':
    unittest.main()
