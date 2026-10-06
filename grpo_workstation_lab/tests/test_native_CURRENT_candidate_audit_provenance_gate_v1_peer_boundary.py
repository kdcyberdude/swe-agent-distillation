"""Effective metadata gate and unchanged raw/state gates on CPU fixtures only."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from grpo_workstation_lab.tests import test_native_CURRENT_candidate_audit_provenance_gate_v1 as fixture

shim = fixture.shim
LAB = fixture.LAB


class Peer(unittest.TestCase):
    def test_distinct_audit_refs_reach_original_gate_but_raw_or_state_mismatch_refuses(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertNotIn('torch', sys.modules)
        for changed in (None, 'raw', 'state'):
            with self.subTest(changed=changed), tempfile.TemporaryDirectory(dir=LAB) as folder:
                core, data, output, parities, paths = fixture.bundle(folder)
                root = Path(folder)
                closure = shim.core.checked(data.manifest['original_CURRENT_baseline_closure'])
                owner = shim.core.checked(closure['owner']); owner['main_pid'] = 12
                closure['owner'] = fixture.write(Path(closure['owner']['path']), owner)
                before_manifest = shim.core.checked(closure['manifest']); before_manifest['id'] = 'BASE'
                closure['manifest'] = fixture.write(Path(closure['manifest']['path']), before_manifest)
                terminal = {'original_owner': owner, 'actual_terminal': {'state': 'inactive', 'main_pid': 0}}
                closure['terminal'] = fixture.write(Path(closure['terminal']['path']), terminal)
                helper = root / 'CPU_only_closure.py'; helper.write_text('# CPU fixture only\n')
                closure['closure_helper'] = {'path': str(helper), 'sha256': shim.core.sha(helper)}
                closure['ended_lease'] = {'ended': True, 'id': 'BASE', 'unit': owner['unit'],
                    'main_pid_at_launch': '12', 'terminal_proof': closure['terminal']['path'],
                    'terminal_proof_sha256': closure['terminal']['sha256']}
                payload = root / 'CPU_gradient_fixture'; payload.write_bytes(b'CPU fixture only')
                gradients = {'path': str(payload), 'sha256': shim.core.sha(payload)}
                initial = {'optimizer': {'optimizer_step_values': [4.]}, 'rng': 'P4_CPU_fixture'}
                output.update(losses=[1.] * 24, grad_norm=.25, rounds=24, real_segments=24)
                for rank, spec in list(closure['all6_preclip'].items()):
                    row = shim.core.checked(spec)
                    row.update(manifest_sha256=closure['manifest']['sha256'], initial_state=copy.deepcopy(initial),
                        diagnostic_gradients=gradients, prepared_buffers=list(range(240)),
                        selected_outputs=list(range(24)), candidate_optimizer_steps_at_comparison=0,
                        scope_closed_before_inspection=True, **{key: output[key] for key in
                            ('losses', 'grad_norm', 'rounds', 'real_segments')})
                    if changed == 'state': row['initial_state']['rng'] = 'wrong_saved_rng'
                    closure['all6_preclip'][rank] = fixture.write(Path(spec['path']), row)
                manifest = data.manifest
                manifest.update(id='FAST', source_sha256={str(helper.relative_to(LAB.parent)): shim.core.sha(helper)},
                    original_CURRENT_baseline_closure=fixture.write(Path(closure['manifest']['path']).parent / 'closure.json', closure))
                fixture.write(data.args.runtime_manifest, manifest)
                instance = object.__new__(shim.CandidateRuntime)
                instance.manifest, instance.args, instance.initial = manifest, data.args, initial
                instance.closed, instance.gated = True, False
                instance.state = lambda *args: initial
                instance.memory_gate = lambda: {'whole_CPU_cache_memory_eligible': True}
                instance.profile = {'prepared_buffers': list(range(240))}; instance.selected = list(range(24))
                instance.stream_state, instance.ready_link = {'all61_original_configs_restored': True}, None
                instance.namespace = {'_OPTIMIZER_STEPS': 0, 'torch': SimpleNamespace(
                    tensor=lambda value, device: SimpleNamespace(item=lambda: value), cuda=SimpleNamespace(
                        max_memory_allocated=lambda device: 0, max_memory_reserved=lambda device: 0)),
                    'dist': SimpleNamespace(get_rank=lambda: 0, all_reduce=lambda *args, **kw: None,
                        ReduceOp=SimpleNamespace(MIN='MIN'))}
                instance._step = lambda *args: self.fail('No optimizer action in CPU fixture')
                request = SimpleNamespace(controlled_arm='candidate', runtime_manifest=data.args.runtime_manifest)
                mocks = {'exact_prefix_factory25_zero_step_worker_v1': SimpleNamespace(save_gradients=lambda *args: gradients),
                    'exact_prefix_factory25_same_state_worker_v1': SimpleNamespace(compare_gradients=lambda *args:
                        {'all_six_ranks_exact_equal': changed != 'raw', 'comparison_tolerance': None}),
                    'learner_suffix_discriminator_v2': SimpleNamespace(atomic_new_json=lambda path, row: fixture.write(path, row))}
                with patch.dict(sys.modules, mocks), patch.object(shim, 'CORE', core), \
                        patch.object(shim, 'metadata_gate', return_value={'CPU_fixture': True}), \
                        patch.dict(os.environ, {'INVOCATION_ID': 'c' * 32}):
                    if changed is None: instance.before_clip(None, None, 'CPU_fixture', output, request)
                    else:
                        with self.assertRaisesRegex(ValueError, 'raw mismatch preserved'):
                            instance.before_clip(None, None, 'CPU_fixture', output, request)
                proof = json.loads((paths['candidate'] / 'candidate/preclip/native-audit-provenance-rank0.json').read_text())
                self.assertEqual(proof['status'], 'pass')
                self.assertNotEqual(parities['candidate']['audit_receipts'], parities['baseline']['audit_receipts'])
                self.assertEqual(instance.gated, changed is None)
                if changed is not None:
                    with self.assertRaisesRegex(ValueError, 'raw-gradient gate'): instance.step(None, None)


if __name__ == '__main__': unittest.main()
