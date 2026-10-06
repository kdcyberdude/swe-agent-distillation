"""CPU namespace/admission and real AdamW/gradient no-step worker checks."""
import contextlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import torch
from safetensors.torch import load_file

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'orchestration')]
import exact_prefix_factory25_zero_step_worker_v1 as old_worker
import exact_prefix_factory25_zero_step_worker_v3 as worker
import launch_exact_prefix_factory25_zero_step_parent_v1 as parent


class PrefixParentChecks(unittest.TestCase):
    def args(self, **changes):
        return NS(**({'id': 'RESUMEXACTPREFIXCPUCHECK', 'execute': False, 'update': None,
            'rollouts': None, 'provenance': None, 'native_current_values': None,
            'model_receipt': None, 'model_receipt_sha': None} | changes))

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_dry_missing_partial_and_used_namespace_cannot_launch(self):
        with patch.object(parent.c, 'live_preflight', side_effect=AssertionError('GPU/resource action')):
            manifest, ready = parent.build(self.args())
            self.assertIsNone(manifest)
            self.assertFalse(ready['launch_admitted'])
            self.assertEqual(ready['optimizer_steps'], 0)
            self.assertIsNone(ready['comparison_tolerance'])
            with self.assertRaisesRegex(RuntimeError, 'Execution requires'):
                parent.build(self.args(execute=True))
            with self.assertRaisesRegex(RuntimeError, 'All exact'):
                parent.build(self.args(rollouts=Path('/tmp/not-an-actual-group')))
            with self.assertRaisesRegex(RuntimeError, 'fresh benchmark ID'):
                parent.build(self.args(id='RESUMEXACTPREFIX../BAD'))
            with tempfile.TemporaryDirectory() as directory:
                campaign = Path(directory)
                (campaign / 'experiments').mkdir()
                (campaign / 'experiments/RESUMEXACTPREFIXALREADYUSED').mkdir()
                with patch.object(parent, 'G', campaign):
                    with self.assertRaisesRegex(RuntimeError, 'already exists'):
                        parent.build(self.args(id='RESUMEXACTPREFIXALREADYUSED'))

    def test_preflight_is_final_namespace_and_rejects_production_or_zero_variance(self):
        for name in ('owned_start', 'load_checkpoint1', '_original_preflight', 'save_gradients'):
            self.assertTrue(getattr(worker, name).__globals__ is worker.__dict__, name)
        self.assertIs(worker.learner, old_worker.learner)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {name: root / name for name in ('benchmark_prepared_rollouts',
                'benchmark_provenance', 'benchmark_native_current_values')}
            for path in paths.values(): path.write_text('{}')
            pins = {str(path): worker.controls.digest(path) for path in paths.values()}
            manifest = {'benchmark_mode': 'same_checkpoint1_fresh_next_group_zero_step',
                'candidate_checkpoint_consumption': False, 'diagnostic_local_gradients': True,
                'production_admission': False, 'comparison_tolerance': None,
                'update_dir': str(root / 'checkpoint1'), 'source_sha256': pins,
                **{name: str(path) for name, path in paths.items()}}
            with (patch.object(worker, '_original_preflight', return_value=(manifest, {'updates_completed': 1}, None)),
                patch.object(worker.controls, 'pinned', side_effect=lambda path, _: Path(path)),
                patch.object(worker.benchmark, 'prepare', return_value={'zero_variance': False}) as prepare):
                checked, metadata, inputs = worker.preflight(root / 'manifest.json')
                self.assertIs(checked, manifest)
                self.assertEqual(prepare.call_args.args, (*paths.values(), root / 'checkpoint1'))
                manifest['production_admission'] = True
                with self.assertRaisesRegex(ValueError, 'production'): worker.preflight(root / 'manifest.json')
                manifest['production_admission'] = False
                prepare.return_value = {'zero_variance': True}
                with self.assertRaisesRegex(ValueError, 'zero-variance'): worker.preflight(root / 'manifest.json')

    def test_actual_parent_keeps_original_export_inputs_and_fresh_workload_distinct(self):
        with tempfile.TemporaryDirectory(dir=G / 'experiments', prefix='CPU_PREFIX_ADMISSION_') as directory:
            root = Path(directory)
            export = root / 'checkpoint1'; export.mkdir()
            original = [root / 'original_prepared.json', root / 'original_provenance.json']
            fresh = [root / name for name in ('fresh_prepared.json', 'fresh_provenance.json', 'fresh_native.json')]
            for path in original + fresh: path.write_text('{}')
            (root / 'manifest.json').write_text(json.dumps({'iteration': 4, 'partition': 'train'}))
            model = G / 'reports/root_current_model_full_hash_and_identity_resume_v3.json'
            one_source = {str(Path(parent.__file__).relative_to(parent.R)): parent.p.sha(Path(parent.__file__))}
            with (patch.object(parent, 'source_pins', return_value=one_source),
                patch.object(parent.restore_parent, 'actual_inputs', return_value=tuple(original)) as first_export,
                patch.object(parent, 'validate_manifest_without_writing', return_value={'CPU_fixture': True}) as gate,
                patch.object(parent.c, 'live_preflight', side_effect=AssertionError('runtime action'))):
                manifest, ready = parent.build(self.args(update=export, rollouts=fresh[0],
                    provenance=fresh[1], native_current_values=fresh[2], model_receipt=model,
                    model_receipt_sha=parent.p.sha(model)))
            first_export.assert_called_once()
            gate.assert_called_once_with(manifest)
            self.assertEqual(manifest['prepared_rollouts'], str(original[0]))
            self.assertEqual(manifest['prepared_provenance'], str(original[1]))
            self.assertEqual([manifest[name] for name in ('benchmark_prepared_rollouts',
                'benchmark_provenance', 'benchmark_native_current_values')], [str(path) for path in fresh])
            self.assertEqual(manifest['current_model_identity'], {'path': str(model), 'sha256': parent.p.sha(model)})
            self.assertEqual(manifest['resource_request']['physical_gpu_indices'], list(range(6)))
            self.assertFalse(manifest['production_admission'])
            self.assertEqual(manifest['optimizer_steps'], 0)
            self.assertEqual(manifest['benchmark_mode'], 'same_checkpoint1_fresh_next_group_zero_step')

    def test_real_AdamW_backward_gradient_export_no_step_and_changed_input_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = torch.nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
            model(torch.ones(1, 2, dtype=torch.bfloat16)).square().sum().backward()
            optimizer.step(); optimizer.zero_grad(set_to_none=True)
            state = worker.state_summary(optimizer.state_dict())
            manifest_path = root / 'manifest.json'; manifest_path.write_text('{}')
            manifest = {'source_sha256': {}}
            def backward(*args):
                with self.assertRaisesRegex(RuntimeError, 'steps are forbidden'): optimizer.step()
                model(torch.ones(1, 2, dtype=torch.bfloat16)).square().sum().backward()
                return {'grad_norm': float(model.weight.grad.double().norm()), 'optimizer_steps': 0}
            with (patch.object(worker, 'owned_start', return_value=(manifest, {}, {}, root, 0, {'CPU_fixture': True})),
                patch.object(worker, 'immutable_inputs', return_value={'CPU_fixture_file': 'unchanged'}),
                patch.object(worker, 'load_checkpoint1', return_value=(model, optimizer, torch.device('cpu'), state)),
                patch.object(worker.benchmark, 'factory25_scope', side_effect=contextlib.nullcontext),
                patch.object(worker.benchmark, 'run', side_effect=backward),
                patch.object(torch.cuda, 'get_rng_state', side_effect=lambda _: torch.get_rng_state()),
                patch.object(torch.cuda, 'max_memory_allocated', return_value=0),
                patch.object(torch.cuda, 'max_memory_reserved', return_value=0),
                patch.object(torch.distributed, 'destroy_process_group') as destroy,
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-fixture-no-service'})):
                worker.run(manifest_path)
                destroy.assert_called_once()
            result = json.loads((root / 'rank_0_result.json').read_text())
            self.assertEqual(worker.state_summary(optimizer.state_dict()), state)
            self.assertEqual(result['optimizer_steps'], 0)
            self.assertFalse(result['candidate_checkpoint_consumption'])
            saved = load_file(str(root / 'gradients-rank0.safetensors'))
            torch.testing.assert_close(saved['weight.local_fp32'], model.weight.grad.float(), rtol=0, atol=0)
            torch.testing.assert_close(saved['weight.local_bf16'], model.weight.grad, rtol=0, atol=0)
            self.assertIsNone(result['diagnostic_gradients']['comparison_tolerance'])
            self.assertGreater(result['worker_elapsed_seconds'], 0)
            changed_root = root / 'failure'; changed_root.mkdir()
            changed_manifest = changed_root / 'manifest.json'; changed_manifest.write_text('{}')
            with (patch.object(worker, 'owned_start', return_value=(manifest, {}, {}, changed_root, 0, {})),
                patch.object(worker, 'immutable_inputs', side_effect=[{'file': 'old'}, {'file': 'changed'}]),
                patch.object(worker, 'load_checkpoint1', return_value=(model, optimizer, torch.device('cpu'), state)),
                patch.object(worker.benchmark, 'factory25_scope', side_effect=contextlib.nullcontext),
                patch.object(worker.benchmark, 'run', side_effect=backward),
                patch.object(torch.cuda, 'get_rng_state', side_effect=lambda _: torch.get_rng_state()),
                patch.object(torch.distributed, 'destroy_process_group'),
                patch.dict(os.environ, {'INVOCATION_ID': 'CPU-fixture-no-service'})):
                with self.assertRaisesRegex(ValueError, 'files changed'): worker.run(changed_manifest)
            self.assertTrue((changed_root / 'rank_0_failure.json').exists())
            self.assertFalse((changed_root / 'rank_0_result.json').exists())


if __name__ == '__main__':
    unittest.main()
