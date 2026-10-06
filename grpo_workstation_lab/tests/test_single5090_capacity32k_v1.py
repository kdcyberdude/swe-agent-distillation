"""Numeric-only capacity geometry/parser/reserve and original error propagation."""
import copy
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import single5090_capacity32k_parent_v1 as parent
import single5090_capacity_numeric_v1 as numeric


class CapacityChecks(unittest.TestCase):
    def test_exact_single_GPU32k_controls_and_resource_bounds(self):
        manifest = parent.build(); args = manifest['actor_argv']; req = manifest['resource_request']
        for key, value in {'--pipeline-parallel-size': '1', '--tensor-parallel-size': '1', '--max-model-len': '32768',
            '--max-num-seqs': '1', '--max-num-batched-tokens': '1024', '--kv-cache-memory-bytes': '4831838208',
            '--block-size': '16', '--max-lora-rank': '32', '--port': '8037'}.items():
            self.assertEqual(args[args.index(key)+1], value)
        self.assertIn('--no-async-scheduling', args); self.assertIn('--language-model-only', args)
        self.assertNotIn('--cpu-offload-gb', args); self.assertNotIn('--enable-trace-replay', args)
        self.assertEqual((req['physical_gpu_indices'], req['timeout_seconds'], req['host_ram_peak_gib_estimate'],
            req['cpu_threads'], req['per_gpu_reserve_gib'], req['docker_slots']), ([1], 900, 64, 8, 2, 0))

    def test_environment_has_no_3PP_or_policy_capture_hooks(self):
        with patch.dict(os.environ, {'GRPO_LAB_CAPTURE_DIR': '/wrong', 'VLLM_PP_LAYER_PARTITION': '20,20,20',
            'VLLM_CPU_OFFLOAD_GB': '8', 'OPENAI_API_KEY': 'not-a-real-key'}):
            env = parent.environment(parent.OUT / 'cache')
        self.assertFalse(any(k.startswith('GRPO_LAB_') for k in env))
        self.assertNotIn('VLLM_PP_LAYER_PARTITION', env); self.assertNotIn('VLLM_CPU_OFFLOAD_GB', env)
        self.assertNotIn('OPENAI_API_KEY', env)
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1'); self.assertEqual(env['VLLM_USE_V2_MODEL_RUNNER'], '1')

    def response(self):
        body = numeric.request_body()
        return body, {'model': body['model'], 'choices': [{'index': 0, 'prompt_token_ids': body['prompt'],
            'token_ids': list(range(8)), 'logprobs': {'token_logprobs': [-1.] * 8}, 'finish_reason': 'length'}],
            'usage': {'prompt_tokens': 32760, 'completion_tokens': 8, 'total_tokens': 32768}}

    def test_exact_combined32k_response_and_finite_HTTP_values(self):
        body, response = self.response()
        self.assertEqual(len(body['prompt']), 32760); self.assertEqual(body['max_tokens'], 8)
        self.assertEqual(numeric.verify_response(response, body)['combined_tokens'], 32768)
        for mutate in ('prompt', 'nan', 'short', 'usage'):
            bad = copy.deepcopy(response)
            if mutate == 'prompt': bad['choices'][0]['prompt_token_ids'][100] = 999
            if mutate == 'nan': bad['choices'][0]['logprobs']['token_logprobs'][0] = float('nan')
            if mutate == 'short': bad['choices'][0]['token_ids'].pop()
            if mutate == 'usage': bad['usage']['total_tokens'] = 32767
            with self.assertRaises(ValueError): numeric.verify_response(bad, body)

    def test_reserve_bound_accounts_for_allocator_peak_released_since_observation(self):
        self.assertEqual(numeric.peak_free_bound(5 * 2**30, 20 * 2**30, 24 * 2**30), 2**30)
        self.assertEqual(numeric.peak_free_bound(5 * 2**30, 24 * 2**30, 24 * 2**30), 5 * 2**30)

    def test_original_model_returns_and_errors_are_not_suppressed(self):
        class FakeRunner:
            def load_model(self): return 'loaded'
            def initialize_kv_cache(self): return 'cache'
            def capture_model(self): return 'graph'
            def execute_model(self): raise RuntimeError('original model failure')
        with patch.object(numeric, 'record') as observed:
            numeric.patch_runner(SimpleNamespace(GPUModelRunner=FakeRunner))
            self.assertEqual(FakeRunner().load_model(), 'loaded')
            self.assertEqual(observed.call_args.args[1], 'load_model')
            observed.reset_mock()
            with self.assertRaisesRegex(RuntimeError, 'original model failure'): FakeRunner().execute_model()
            observed.assert_not_called()


if __name__ == '__main__': unittest.main()
