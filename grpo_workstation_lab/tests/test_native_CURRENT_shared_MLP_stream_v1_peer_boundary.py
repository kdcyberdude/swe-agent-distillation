"""Independent preclip guards on tiny CPU fixtures; no qualification claim."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import native_CURRENT_shared_MLP_stream_runtime_v1 as runtime
import torch


class Peer(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_exact_raw_gradients_cannot_override_native_parity_or_state(self):
        for changed in ('parity', 'initial_state'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory(dir=LAB) as folder:
                root = Path(folder)
                (root / 'candidate/preclip').mkdir(parents=True)
                def link(name, value):
                    path = root / name
                    path.write_text(json.dumps(value))
                    return {'path': str(path), 'sha256': runtime.sha(path)}
                helper = root / 'CPU_only_closure.py'
                helper.write_text('# Tiny independent fixture only\n')
                helper_link = {'path': str(helper), 'sha256': runtime.sha(helper)}
                source = {'CPU_only_source': 'a' * 64}
                owner = {'unit': 'BASE.service', 'invocation_id': 'b' * 32, 'main_pid': 12}
                base_manifest = link('base_manifest.json', {'id': 'BASE'})
                base_owner = link('base_owner.json', owner)
                terminal = link('terminal.json', {'original_owner': owner,
                    'actual_terminal': {'state': 'inactive', 'main_pid': 0}})
                payload = root / 'CPU_only_gradient'
                payload.write_bytes(b'tiny gradient fixture, no model')
                gradients = {'path': str(payload), 'sha256': runtime.sha(payload)}
                initial = {'optimizer': {'optimizer_step_values': [4.], 'tensor_count': 1}, 'rng': 'saved'}
                output = {'runtime_contract': {'CPU_only': True}, 'source_sha256': source,
                    'losses': [1.] * 23, 'grad_norm': .25, 'rounds': 24, 'real_segments': 23,
                    'parity': {'calls': 140, 'actions': 48238, 'interval_count': 12}}
                baseline = {'kind': 'native_CURRENT_shared_MLP_stream_preclip_rank_v1',
                    'arm': 'baseline', 'rank': 0, 'manifest_sha256': base_manifest['sha256'],
                    'invocation_id': owner['invocation_id'], 'source_sha256': source,
                    'diagnostic_gradients': gradients, 'initial_state': copy.deepcopy(initial),
                    'prepared_buffers': list(range(240)), 'selected_outputs': list(range(24)),
                    'candidate_optimizer_steps_at_comparison': 0, 'scope_closed_before_inspection': True,
                    **{key: copy.deepcopy(output[key]) for key in ('losses', 'grad_norm', 'rounds', 'real_segments', 'parity')}}
                if changed == 'parity': baseline['parity']['actions'] -= 1
                else: baseline['initial_state']['rng'] = 'different_saved_rng'
                baseline_link = link('base_rank0.json', baseline)
                closure = {'kind': 'ROOT_actual_CURRENT_baseline_before_candidate_v1', 'status': 'pass',
                    'source_sha256': source, 'original_worker_epoch_gone': True,
                    'selected_GPU_apps_absent': True, 'raw_gradients_rehashed': True,
                    'all6_preclip': {str(rank): baseline_link for rank in range(6)},
                    'manifest': base_manifest, 'owner': base_owner, 'terminal': terminal,
                    'closure_helper': helper_link, 'ended_lease': {'ended': True, 'id': 'BASE',
                        'unit': owner['unit'], 'main_pid_at_launch': '12', 'terminal_proof': terminal['path'],
                        'terminal_proof_sha256': terminal['sha256']}}
                manifest = {'id': 'FAST', 'unit': 'FAST.service', 'resource_request': {'artifact_root': str(root)},
                    'source_sha256': {str(helper.relative_to(LAB.parent)): helper_link['sha256']},
                    'original_CURRENT_baseline_closure': link('closure.json', closure)}
                manifest_path = root / 'manifest.json'
                manifest_path.write_text(json.dumps(manifest))
                instance = object.__new__(runtime.CurrentRuntime)
                instance.namespace = {'_OPTIMIZER_STEPS': 0, 'torch': SimpleNamespace(
                    tensor=lambda value, device: torch.tensor(value), cuda=SimpleNamespace(
                        max_memory_allocated=lambda device: 0, max_memory_reserved=lambda device: 0)),
                    'dist': SimpleNamespace(get_rank=lambda: 0, all_reduce=lambda *a, **k: None,
                        ReduceOp=SimpleNamespace(MIN='MIN'))}
                instance.manifest = manifest
                instance.initial = initial
                instance.closed = True
                instance.gated = False
                instance.profile = {'prepared_buffers': list(range(240))}
                instance.selected = list(range(24))
                instance.stream_state = {'all61_original_configs_restored': True}
                instance.ready_link = None
                instance.state = lambda *a: initial
                instance.memory_gate = lambda: {'whole_CPU_cache_memory_eligible': True}
                instance._step = lambda *a: self.fail('Step must remain unreachable')
                comparison = SimpleNamespace(compare_gradients=lambda *a: {
                    'all_six_ranks_exact_equal': True, 'comparison_tolerance': None})
                save = SimpleNamespace(save_gradients=lambda *a: gradients)
                request = SimpleNamespace(controlled_arm='candidate', runtime_manifest=manifest_path)
                with patch.dict(sys.modules, {'exact_prefix_factory25_zero_step_worker_v1': save,
                        'exact_prefix_factory25_same_state_worker_v1': comparison}), \
                        patch.dict(os.environ, {'INVOCATION_ID': 'c' * 32}):
                    with self.assertRaisesRegex(ValueError, 'raw mismatch preserved'):
                        instance.before_clip(None, None, 'cpu', output, request)
                row = json.loads((root / 'candidate/preclip/preclip-rank0.json').read_text())
                self.assertTrue(row['comparison_before_clip']['all_six_ranks_exact_equal'])
                self.assertFalse(row['comparison_before_clip']['all6_original_objective_forward_packed_state_exact'])
                self.assertFalse(instance.gated)
                with self.assertRaisesRegex(ValueError, 'raw-gradient gate'):
                    instance.step(None, None)


if __name__ == '__main__': unittest.main()
