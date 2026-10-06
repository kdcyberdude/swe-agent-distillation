"""CPU lifecycle and closed saved-component gates; full model remains unearned."""
from contextlib import contextmanager
import os
import json
from pathlib import Path
import runpy
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import torch
import BASE_shared_host_MLP_stream_attention_caller_v1 as a
import BASE_shared_host_MLP_stream_cycle_common_v1 as c
import BASE_shared_host_MLP_stream_cycle_worker_v1 as w
import launch_BASE_shared_host_MLP_stream_cycle_parent_v1 as p


def fixture(bad=False):
    configs = [SimpleNamespace(_attn_implementation=a.ORIGINAL) for _ in range(61)]
    policy = SimpleNamespace(config=configs[0], text_model=SimpleNamespace(layers=[
        SimpleNamespace(self_attn=SimpleNamespace(config=config)) for config in configs[1:]]))
    calls = []
    stats = {'closed': True, 'state_cleared': True, 'all_streams_fenced': not bad,
        'fenced_streams': [True] * 4, 'stream_handles': [11, 12, 13, 14], 'eligible_backwards': 1,
        'eligible_forwards': 2, 'inner_calls': 72, 'drained_calls': 72, 'max_pending_calls': 4,
        'fallback_forwards': 1, 'fallback_lengths': {'32768': 1}}
    @contextmanager
    def scope(device):
        calls.append(('enter', device))
        try: yield
        finally: calls.append('fenced_and_cleared')
    leaf = SimpleNamespace(register_training_backend=lambda: a.BACKEND, stream_scope=scope,
        scope_readout=lambda: stats)
    return policy, configs, leaf, calls


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], ''); self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_default_off_no_leaf_import_and_unearned_profile_refuses(self):
        with patch.dict(sys.modules, {a.BACKEND: None}):
            with a.attention_scope(None, None) as state: self.assertFalse(state['enabled'])
        with self.assertRaisesRegex(RuntimeError, 'both actual'): 
            with a.attention_scope(None, None, enabled=True): self.fail('unearned entry')
        with self.assertRaisesRegex(ValueError, 'Both exact actual'): c.stream_runtime_gates({})

    def test_actual_scope_configs_counters_and_failure_cleanup(self):
        for fail in (False, True):
            policy, configs, leaf, calls = fixture()
            with patch.dict(sys.modules, {a.BACKEND: leaf}):
                if fail:
                    with self.assertRaisesRegex(ValueError, 'branch failure'):
                        with a.attention_scope(policy, 'CPU_fake_device', enabled=True,
                                qualification={'both_actual_components_qualified': True}):
                            raise ValueError('branch failure')
                else:
                    with a.attention_scope(policy, 'CPU_fake_device', enabled=True,
                            qualification={'both_actual_components_qualified': True}) as state:
                        self.assertTrue(all(config._attn_implementation == a.BACKEND for config in configs))
                    self.assertEqual(state['scope_statistics']['inner_calls'], 72)
                    self.assertEqual(state['scope_statistics']['fallback_lengths'], {'32768': 1})
            self.assertTrue(all(config._attn_implementation == a.ORIGINAL for config in configs))
            self.assertEqual(calls[-1], 'fenced_and_cleared'); a.require_closed()

    def test_failed_fence_no_qualified_return_or_live_config(self):
        policy, configs, leaf, _ = fixture(bad=True)
        with patch.dict(sys.modules, {a.BACKEND: leaf}):
            with self.assertRaisesRegex(RuntimeError, 'fully drain'):
                with a.attention_scope(policy, 'CPU_fake_device', enabled=True,
                        qualification={'both_actual_components_qualified': True}): pass
        self.assertTrue(all(config._attn_implementation == a.ORIGINAL for config in configs)); a.require_closed()

    def test_original_update_restore_code_and_effective_common_generator_bindings(self):
        self.assertIs(w._update.__code__, w._stream_worker_source._update.__code__)
        self.assertIs(w._restore.__code__, w._stream_worker_source._restore.__code__)
        self.assertIs(w._MLP_branch.__code__, w._stream_worker_source._cached_branch.__code__)
        self.assertIs(w.shared_factory_scope.__wrapped__.__globals__, vars(w))
        self.assertIs(w.run_backward.__globals__['shared_backward'], w.shared_backward)
        self.assertIs(w.run.__globals__['common'], c)
        self.assertIs(c._owned_start.__globals__['preflight'], c.preflight)
        self.assertIs(c.finish_owned_start.__globals__['_READY'], c._READY)
        self.assertEqual(p._changes['ports'], 4)
        self.assertIn('adapters/BASE_shared_host_MLP_stream_cycle_worker_v1.py', p.EXECUTION_SOURCES)
        self.assertEqual(c.PROFILE['attention_backend'], a.ORIGINAL)

    def test_actual_closed_component_metadata_and_missing_source_refusal(self):
        qualified = c.stream_runtime_gates({'actual_attention_stream_components': c.STREAM_COMPONENTS})
        self.assertTrue(qualified['both_actual_components_qualified'])
        self.assertEqual(set(qualified['components']), {'global8767', 'local8767'})
        self.assertFalse(qualified['whole_model_qualified'])
        with self.assertRaisesRegex(ValueError, 'must be pinned'):
            c.stream_runtime_gates({'actual_attention_stream_components': c.STREAM_COMPONENTS, 'source_sha256': {}})

    def test_stream_scope_fully_closes_before_original_gradient_inspection(self):
        policy, configs, leaf, events = fixture()
        def mlp(*args):
            self.assertTrue(all(config._attn_implementation == a.BACKEND for config in configs))
            events.append('original_MLP_full144_backward'); return {'gradient_test_fixture': True}
        inputs = {'cache_owner_expectation': {'artifact_root': str(LAB / 'experiments/CPU_STREAM_FIXTURE')}}
        with patch.dict(sys.modules, {a.BACKEND: leaf}), patch.object(w.common.controls, 'read_json', return_value={}), \
                patch.object(w.common, 'stream_runtime_gates', return_value={'both_actual_components_qualified': True}), \
                patch.object(w, '_MLP_branch', side_effect=mlp):
            result = w._stream_branch(policy, 'optimizer_fixture', inputs, 'CPU_fake_device', 'directory', {}, 'observer', 'memory')
        self.assertTrue(result['stream_scope_closed_before_gradient_inspection'])
        self.assertEqual(events[-1], 'fenced_and_cleared')
        self.assertTrue(all(config._attn_implementation == a.ORIGINAL for config in configs))

    def test_real_direct_packed_entry_installs_stream_gate_before_dispatch(self):
        # Explicit CPU fixtures cannot return through the enabled compute path:
        # the new stream gate raises our sentinel before the old packed helper.
        pins = {str((LAB / name).relative_to(LAB.parent)): 'f' * 64 for name in p.EXECUTION_SOURCES}
        packet_spec = {'path': '/CPU_fixture_packet', 'sha256': 'a' * 64}
        peer_spec = {'path': '/CPU_fixture_review', 'sha256': 'b' * 64}
        packet = {'kind': 'BASE_shared_host_cycle_v1_CPU_candidate', 'CPU_checks_status': 'pass', 'source_sha256': pins}
        peer = {'kind': 'BASE_shared_host_cycle_v1_independent_source_review', 'status': 'pass_CPU_source_scope_only',
            'reviewed_packet': packet_spec, 'source_sha256': pins}
        def checked(path, digest): return packet if str(path) == packet_spec['path'] else peer
        with tempfile.TemporaryDirectory(dir=LAB / 'reports') as directory:
            manifest = Path(directory) / 'manifest.json'
            manifest.write_text(json.dumps({'diagnostic_source_packet': packet_spec,
                'diagnostic_source_review': peer_spec, 'source_sha256': pins}))
            with patch.object(p.original.c, 'checked', side_effect=checked), \
                    patch.object(c, 'mlp_runtime_gates', return_value=None), \
                    patch.object(c, 'stream_runtime_gates', side_effect=RuntimeError('CPU_STREAM_GATE_BEFORE_PACKED')), \
                    patch.object(sys, 'argv', [p.__file__, '--build-packed', '--manifest', str(manifest)]):
                with self.assertRaisesRegex(RuntimeError, 'CPU_STREAM_GATE_BEFORE_PACKED'):
                    runpy.run_path(p.__file__, run_name='__main__')


if __name__ == '__main__': unittest.main()
