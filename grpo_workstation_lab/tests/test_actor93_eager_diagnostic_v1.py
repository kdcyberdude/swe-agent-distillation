"""Focused CPU checks of fresh eager flags and pass-through observations."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace as N
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import actor93_eager_diagnostic_launcher_v1 as launcher
import actor93_eager_geometry_observer_v1 as geometry
import actor93_eager_head_observer_v1 as observer

spec = importlib.util.spec_from_file_location('frozen_head_CPU_fixture',
    LAB / 'tests/test_vllm30_actual_head_row_observer_v1.py')
fixture_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fixture_module)


class EagerDiagnosticCPUChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_flags_and_source_identity_without_model_load(self):
        values = launcher.argv()
        self.assertNotIn('--enable-prefix-caching', values)
        for flag in ('--no-enable-prefix-caching', '--enforce-eager', '--enable-chunked-prefill',
                '--enable-prompt-tokens-details'):
            self.assertIn(flag, values)
        for flag, value in (('--max-num-seqs', '1'), ('--max-num-batched-tokens', '2048'),
                ('--max-model-len', '32768'), ('--pipeline-parallel-size', '3')):
            self.assertEqual(values[values.index(flag) + 1], value)
        self.assertIn('"custom_ops":["none"]', values[-1])
        self.assertIn('"emulate_precision_casts":true', values[-1])
        launcher.verify_sources()

    def test_actual_prefix_capture_and_three_targets_in_two_native_requests(self):
        runner, hidden, batch, config, original, delegated = fixture_module.fixture()
        first = dict(config['targets'][0], label='first', prefix_ids_sha256='0' * 64)
        second = dict(first, label='second', prefix_tokens=4,
            prefix_ids_sha256=observer.ids_sha([2, 4, 6, 8]))
        late = dict(first, label='late', prefix_tokens=5, request_prompt_tokens=2,
            request_prompt_sha256=observer.ids_sha([2, 8]),
            prefix_ids_sha256=observer.ids_sha([2, 8, 9, 10, 11]))
        config['targets'] = [first, second, late]
        captured = []
        with patch.object(observer, 'armed', return_value={}), \
             patch.object(observer, 'rank_identity', return_value={'pp_rank': 2, 'uuid': 'CPU_fixture'}), \
             patch.object(observer, 'write_capture', side_effect=lambda c, label, h, row, t: captured.append(row)):
            wrapped = observer.wrap_sample(original, config, 'CPU_fixture', torch)
            wrapped(runner, hidden, batch, None)
            runner.req_states.total_len.gpu[0] = 4
            runner.req_states.all_token_ids.gpu = torch.tensor([[2, 4, 6, 8]])
            wrapped(runner, hidden, batch, None)
            batch.req_ids = ['late-native']
            runner._grpo_v2_requests['late-native'] = {'prompt_sha256': late['request_prompt_sha256'],
                'prompt_token_count': 2}
            runner.req_states.total_len.gpu[0] = 5
            runner.req_states.all_token_ids.gpu = torch.tensor([[2, 8, 9, 10, 11]])
            wrapped(runner, hidden, batch, None)
        self.assertEqual(len(delegated), 3)
        self.assertEqual([row['historical_prefix_equal'] for row in captured], [False, True, True])
        self.assertEqual(captured[0]['actual_prefix_ids'], [2, 4, 6])
        self.assertEqual(captured[2]['native_request_id'], 'late-native')
        self.assertEqual(runner.model.calls, 3)
        self.assertNotIn('compute_logits', runner.model.__dict__)
        self.assertNotIn('_get_logits', runner.model.logits_processor.__dict__)

    def test_actual_batch_metadata_and_projection_hook_preserve_values(self):
        batch = N(req_ids=['native'], num_tokens=3, num_tokens_after_padding=3,
            idx_mapping_np=[0], query_start_loc_np=[0, 3], num_computed_tokens_np=[0],
            prefill_len_np=[3], num_computed_prefill_tokens_np=[0], is_prefilling_np=[True], has_prefill=True)
        scheduled = N(total_num_scheduled_tokens=3, num_scheduled_tokens={'native': 3})
        descriptor = N(cg_mode=N(name='NONE'), num_tokens=3)
        runner = N()
        calls, records = [], []
        def original(*args): calls.append(args); return batch
        with patch.object(observer, 'armed', return_value={}), \
             patch.object(geometry, 'identity', return_value={'pp_rank': 0, 'uuid': 'CPU_fixture'}), \
             patch.object(geometry, 'emit', side_effect=lambda c, row: records.append(row)):
            returned = geometry.wrap_prepare_inputs(original, {}, 'CPU_fixture')(runner, scheduled, N(), descriptor)
            self.assertIs(returned, batch)
            self.assertEqual(len(calls), 1)
            module = torch.nn.Linear(4, 2, bias=False)
            inputs = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            expected = module(inputs)
            module.register_forward_pre_hook(geometry.projection_hook(runner,
                'language_model.model.layers.20.self_attn.qkv_proj', {}))
            self.assertTrue(torch.equal(module(inputs), expected))
        self.assertEqual(records[0]['num_scheduled_tokens_by_request'], {'native': 3})
        self.assertEqual(records[1]['actual_projection_M'], 3)
        self.assertEqual(records[1]['local_layer'], 20)

    def test_runtime_flags_tamper_rejection(self):
        c = N(model_config=N(enforce_eager=True), cache_config=N(enable_prefix_caching=False),
            scheduler_config=N(max_num_seqs=1, max_num_batched_tokens=2048, enable_chunked_prefill=True),
            compilation_config=N(custom_ops=['none'], inductor_compile_config={'emulate_precision_casts': True}))
        geometry.runtime_gate(N(vllm_config=c))
        c.cache_config.enable_prefix_caching = True
        with self.assertRaises(RuntimeError): geometry.runtime_gate(N(vllm_config=c))


if __name__ == '__main__': unittest.main()
