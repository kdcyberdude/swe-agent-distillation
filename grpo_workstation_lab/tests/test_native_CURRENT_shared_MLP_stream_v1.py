"""Focused CPU source/entry/gate fixtures; no model, state payload or CUDA read."""
import ast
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
import native_CURRENT_shared_MLP_stream_update_v1 as entry
import native_CURRENT_shared_MLP_stream_runtime_v1 as runtime
import resum_grpo_training_native_value_v6 as original
import torch


def args(path, **changes):
    result = dict(base=LAB.parent / 'models/gemma-4-31b-it-qat-w4a16-ct', rollouts=path,
        provenance=path.parent / 'proof.json', output=path.parent / 'new', native_current_values=path.parent / 'native.json',
        resume=None, resume_compatibility=None, policy_version='base', next_policy_version='native-p1',
        base_sha256='1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20',
        policy_factory='qat_bf16_recomputed_policy_v25', learning_rate=1e-5, maximum_segment_tokens=32768,
        backward_only=False, preflight=False, execute=False, controlled_arm=None, runtime_manifest=None)
    return SimpleNamespace(**{**result, **changes})


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_dry_and_long_original_CLI_before_changed_import(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prepared_rollouts.json'
            path.write_text(json.dumps([{'segments': [{'input_ids': [1] * 8768}]}]))
            with patch.dict(sys.modules, {'native_CURRENT_shared_MLP_stream_runtime_v1': None}), \
                    patch.dict(os.environ, {}, clear=False), patch.object(original, 'update', side_effect=RuntimeError('ORIGINAL_CLI_REACHED')) as call:
                os.environ.pop('CUBLAS_WORKSPACE_CONFIG', None)
                self.assertTrue(entry.run(args(path))['whole_original_fallback'])
                request = args(path, execute=True, controlled_arm='candidate')
                with self.assertRaisesRegex(RuntimeError, 'ORIGINAL_CLI_REACHED'): entry.run(request)
                parsed = call.call_args.args[0]
                self.assertFalse(hasattr(parsed, 'controlled_arm'))
                self.assertFalse(hasattr(parsed, 'runtime_manifest'))
                call.reset_mock()
                with self.assertRaises(SystemExit): entry.run(args(path, execute=True, base_sha256='bad'))
                call.assert_not_called()  # Actual original CLI validation executes before update.

    def test_default_off_and_changed_fallback_flags_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'prepared_rollouts.json'
            path.write_text(json.dumps([{'segments': [{'input_ids': [1] * 8767}]}]))
            with patch.dict(sys.modules, {'native_CURRENT_shared_MLP_stream_runtime_v1': None}):
                self.assertFalse(entry.run(args(path))['changed_runtime_enabled'])
                with self.assertRaisesRegex(ValueError, 'exact ROOT runtime manifest'):
                    entry.run(args(path, execute=True, controlled_arm='candidate'))
            with patch.dict(os.environ, {'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}):
                with self.assertRaisesRegex(ValueError, 'unchanged original flag'):
                    entry.run(args(path, execute=True))

    def test_inverse_AST_original_math_schedule_step_export_history(self):
        tree = runtime.update_tree(original)
        names = {'_current_runtime.close_backward', '_current_runtime.before_clip'}
        counts = {name: 0 for name in names}
        for node in ast.walk(tree):
            if not hasattr(node, 'body') or not isinstance(node.body, list): continue
            for child in list(node.body):
                if isinstance(child, ast.Expr) and isinstance(child.value, ast.Call) and ast.unparse(child.value.func) in names:
                    counts[ast.unparse(child.value.func)] += 1; node.body.remove(child)
        self.assertEqual(counts, {name: 1 for name in names})
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(original._step_tree, include_attributes=False))
        compile(runtime.update_tree(original), runtime.__file__, 'exec')

    def test_actual_generated_original_loop_padding_and_hooks(self):
        tree = runtime.update_tree(original)
        core = next(node for node in ast.walk(tree) if isinstance(node, ast.Try)
            and any(isinstance(child, ast.For) and ast.unparse(child.iter) == 'schedule' for child in node.body))
        schedule_loop = next(node for node in core.body if isinstance(node, ast.For) and ast.unparse(node.iter) == 'schedule')
        close = next(node for node in core.body if isinstance(node, ast.Expr) and ast.unparse(node).startswith('_current_runtime.close_backward'))
        output = next(node for node in core.body if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'output')
        gate = next(node for node in core.body if isinstance(node, ast.Expr) and ast.unparse(node).startswith('_current_runtime.before_clip'))
        grad_index = next(i for i,n in enumerate(core.body) if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'gradients')
        self.assertLess(core.body.index(close), grad_index)
        calls = [24, 24, 23, 23, 23, 23]
        for rank, real_count in enumerate(calls):
            events = []
            hook = SimpleNamespace(close_backward=lambda: events.append('closed_before_inspection'),
                before_clip=lambda policy, optimizer, device, out, request: events.append(('preclip', out['real_segments'])))
            def backward(policy, rollout, segment, advantage, device):
                events.append(('round', segment)); return float(segment)
            namespace = {'schedule': [(None, n, 1. if n < real_count else 0., n < real_count) for n in range(24)],
                'losses': [], 'backward_segment': backward, '_current_runtime': hook, 'policy': None, 'optimizer': None,
                'device': None, 'args': SimpleNamespace(rollouts=Path('/CPU_fixture')), 'CONTRACT': {}, 'rank': rank,
                'identity': {}, 'os': SimpleNamespace(getpid=lambda: 1, environ={'INVOCATION_ID': 'f'*32}), 'Path': Path,
                'elapsed': 1., 'torch': SimpleNamespace(cuda=SimpleNamespace(max_memory_allocated=lambda d: 0)),
                'rollouts': [SimpleNamespace(segments=[SimpleNamespace(input_ids=[1,2])])], 'norm': .3556432450771167,
                'parity': {'calls':140,'actions':48238}, 'base_after_backward': {}, 'runtime_contract':lambda a:{},
                'admission': {'source_sha256': {}}}
            block = ast.Module(body=copy.deepcopy([schedule_loop, close, output, gate]), type_ignores=[])
            exec(compile(ast.fix_missing_locations(block), runtime.__file__, 'exec'), namespace)
            self.assertEqual(len([row for row in events if isinstance(row, tuple) and row[0]=='round']), 24)
            self.assertEqual(events[-2:], ['closed_before_inspection', ('preclip', real_count)])
            self.assertEqual(len(namespace['losses']), real_count)
            self.assertEqual(namespace['output']['optimizer_steps'], 0)

    def test_original_P4_compatibility_exact_metadata_no_payloads(self):
        directory = LAB / 'experiments/RESUMNATIVEK6UPDATE4/updated'
        state = json.loads((directory / 'training_state.json').read_text())
        fake = SimpleNamespace(CONTRACT=state['contract'], configure_policy_factory=lambda name: None,
            verify_resume=lambda *values: state)
        namespace = {'CONTRACT': {**state['contract'], **runtime.DELTA}}
        with tempfile.TemporaryDirectory() as folder:
            packet = Path(folder) / 'CPU_fixture_packet.json'; packet.write_text('{}')
            with patch.object(runtime, 'PACKET', packet):
                receipt = runtime.original_compatibility(fake, namespace, directory)
        self.assertEqual(receipt['updates_completed'], 4)
        self.assertEqual(receipt['rank_state_sha256'], state['rank_state_sha256'])
        self.assertEqual(receipt['original_source_sha256'], state['source_sha256'])
        self.assertEqual(receipt['successor_contract'], namespace['CONTRACT'])
        self.assertFalse(receipt['checkpoint_files_changed'])
        fake.CONTRACT = {'wrong': 'source'}
        with self.assertRaisesRegex(ValueError, 'genuine original P4'):
            runtime.original_compatibility(fake, namespace, directory)

    def test_earned_actual_P4_parent_metadata_gate_refuses_input_changes(self):
        gate = runtime.earned_gate(runtime.ORIGINAL_GATE)
        values = {**gate['spec'], 'controlled_arm': 'baseline',
            'runtime_manifest': LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1/manifest.json'}
        for name in ('base','rollouts','provenance','native_current_values','output','resume','resume_compatibility'):
            if values.get(name) is not None: values[name] = Path(values[name])
        request = SimpleNamespace(**values)
        artifact = LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTBASE1'
        manifest = {'kind': 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1', 'production_admission': False,
            'campaign_counter_mutations': 0, 'new_rollouts': 0, 'comparison_tolerance': None,
            'admission_registry': str(artifact / 'CPU_fixture_admissions.json'),
            'resource_request': {'artifact_root': str(artifact)}}
        selected = {'maximum_full_segment_tokens': 8534}
        with patch.object(original, 'verify_resume', side_effect=AssertionError('Payload rehash forbidden in earned metadata fixture')):
            ready = runtime.parent_cpu_ready(request, manifest, selected, runtime.ORIGINAL_GATE)
            self.assertEqual(ready['updates_before'], 4)
            self.assertFalse(ready['qualification_claimed'])
            self.assertEqual(ready['runtime_contract']['kind'], runtime.DELTA['kind'])
            self.assertEqual(ready['original_resume_compatibility_payload']['original_resume_CPU_gate'], runtime.ORIGINAL_GATE)
            request.native_current_values = LAB / 'CPU_fixture_wrong_native_path.json'
            with self.assertRaisesRegex(ValueError, 'specification changed: native_current_values'):
                runtime.parent_cpu_ready(request, manifest, selected, runtime.ORIGINAL_GATE)

    def test_soleStep_refuses_without_complete_raw_gate_or_open_scope(self):
        instance = object.__new__(runtime.CurrentRuntime)
        instance.namespace = {'_OPTIMIZER_STEPS': 0}; instance._step = lambda *a: self.fail('Forbidden Step')
        for closed, gated in ((False,False),(True,False),(False,True)):
            instance.closed, instance.gated = closed, gated
            with self.assertRaisesRegex(ValueError, 'raw-gradient gate'): instance.step(None, None)

    def test_actual_READY_digest_and_creator_edges_rechecked(self):
        instance = object.__new__(runtime.CurrentRuntime)
        with tempfile.TemporaryDirectory() as directory:
            creator = Path(directory) / 'creator.json'; creator.write_text('{}')
            ready = Path(directory) / 'ready.json'; ready.write_text(json.dumps({'build_receipts': {
                'dense': {'path':str(creator),'sha256':runtime.sha(creator)}}}))
            instance.ready_link = {'path':str(ready),'sha256':runtime.sha(ready)}
            instance.require_ready_unchanged()
            creator.write_text('{"changed":true}')
            with self.assertRaisesRegex(ValueError, 'Exact saved source/state link'): instance.require_ready_unchanged()

    def test_actual_preclip_raw_mismatch_preserved_and_closed_owner_required(self):
        with tempfile.TemporaryDirectory(dir=LAB) as folder:
            root = Path(folder); preclip = root / 'candidate/preclip'; preclip.mkdir(parents=True)
            def link(name, value):
                path = root / name; path.write_text(json.dumps(value))
                return {'path': str(path), 'sha256': runtime.sha(path)}
            helper = root / 'ROOT_closure.py'; helper.write_text('# CPU fixture closure helper\n')
            helper_link = {'path': str(helper), 'sha256': runtime.sha(helper)}
            source = {'CPU_fixture_source.py': 'a' * 64}
            owner = {'unit': 'BASE.service', 'invocation_id': 'b' * 32, 'main_pid': 123}
            base_manifest = link('BASE_manifest.json', {'id': 'BASE'})
            owner_link = link('BASE_owner.json', owner)
            terminal = link('terminal.json', {'original_owner': owner,
                'actual_terminal': {'state': 'inactive', 'main_pid': 0}})
            gradient_path = root / 'CPU_fixture_gradient_bytes'; gradient_path.write_bytes(b'CPU fixture only')
            gradients = {'path': str(gradient_path), 'sha256': runtime.sha(gradient_path)}
            initial = {'optimizer': {'tensor_count': 1, 'optimizer_step_values': [4.]}, 'rng': 'CPU_fixture'}
            output = {'runtime_contract': {'CPU_fixture': True}, 'source_sha256': source,
                'losses': [1.] * 23, 'grad_norm': .25, 'rounds': 24, 'real_segments': 23,
                'parity': {'calls': 140, 'actions': 48238}}
            baseline = {'kind': 'native_CURRENT_shared_MLP_stream_preclip_rank_v1', 'arm': 'baseline', 'rank': 0,
                'manifest_sha256': base_manifest['sha256'], 'invocation_id': owner['invocation_id'], 'source_sha256': source,
                'diagnostic_gradients': gradients, 'initial_state': initial, 'prepared_buffers': list(range(240)),
                'selected_outputs': list(range(24)), 'candidate_optimizer_steps_at_comparison': 0,
                'scope_closed_before_inspection': True,
                **{k: output[k] for k in ('losses','grad_norm','rounds','real_segments','parity')}}
            baseline_link = link('BASE_preclip_rank0.json', baseline)
            closure = {'kind': 'ROOT_actual_CURRENT_baseline_before_candidate_v1', 'status': 'pass', 'source_sha256': source,
                'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True, 'raw_gradients_rehashed': True,
                'all6_preclip': {str(rank): baseline_link for rank in range(6)}, 'manifest': base_manifest,
                'owner': owner_link, 'terminal': terminal, 'closure_helper': helper_link,
                'ended_lease': {'ended': True, 'id': 'BASE', 'unit': owner['unit'], 'main_pid_at_launch': '123',
                    'terminal_proof': terminal['path'], 'terminal_proof_sha256': terminal['sha256']}}
            manifest = {'id': 'FAST', 'unit': 'FAST.service', 'resource_request': {'artifact_root': str(root)},
                'source_sha256': {str(helper.relative_to(LAB.parent)): helper_link['sha256']},
                'original_CURRENT_baseline_closure': link('closure.json', closure)}
            manifest_path = root / 'FAST_manifest.json'; manifest_path.write_text(json.dumps(manifest))
            request = SimpleNamespace(controlled_arm='candidate', runtime_manifest=manifest_path)
            events = []
            fake_torch = SimpleNamespace(tensor=lambda value, device: torch.tensor(value), cuda=SimpleNamespace(
                max_memory_allocated=lambda device: 0, max_memory_reserved=lambda device: 0))
            instance = object.__new__(runtime.CurrentRuntime)
            instance.namespace = {'_OPTIMIZER_STEPS': 0, 'torch': fake_torch,
                'dist': SimpleNamespace(all_reduce=lambda *a, **k: None, get_rank=lambda: 0, ReduceOp=SimpleNamespace(MIN='MIN'))}
            instance.manifest = manifest; instance.initial = initial; instance.closed = True; instance.gated = False
            instance.profile = {'prepared_buffers': list(range(240))}; instance.selected = list(range(24))
            instance.stream_state = {'all61_original_configs_restored': True}; instance.ready_link = None
            instance.state = lambda *a: initial; instance.memory_gate = lambda: {'whole_CPU_cache_memory_eligible': True}
            instance._step = lambda *a: self.fail('Step must remain unreachable after raw mismatch')
            save = SimpleNamespace(save_gradients=lambda *a: events.append('save_unclipped') or gradients)
            compare = SimpleNamespace(compare_gradients=lambda *a: events.append('compare_unclipped') or {
                'all_six_ranks_exact_equal': False, 'comparison_tolerance': None})
            with patch.dict(sys.modules, {'exact_prefix_factory25_zero_step_worker_v1': save,
                    'exact_prefix_factory25_same_state_worker_v1': compare}), patch.dict(os.environ, {'INVOCATION_ID': 'c' * 32}):
                with self.assertRaisesRegex(ValueError, 'raw mismatch preserved'):
                    instance.before_clip(None, None, 'cpu', output, request)
                self.assertEqual(events, ['save_unclipped', 'compare_unclipped'])
                receipt = json.loads((preclip / 'preclip-rank0.json').read_text())
                self.assertFalse(receipt['comparison_before_clip']['all_six_ranks_exact_equal'])
                self.assertFalse(instance.gated)
                with self.assertRaisesRegex(ValueError, 'raw-gradient gate'): instance.step(None, None)
                events.clear()
                # Even otherwise exact raw bytes cannot reuse the current invocation as baseline.
                with patch.dict(os.environ, {'INVOCATION_ID': owner['invocation_id']}):
                    with self.assertRaisesRegex(ValueError, 'closed-owner CURRENT baseline'):
                        instance.before_clip(None, None, 'cpu', output, request)
                self.assertEqual(events, ['save_unclipped'])


if __name__ == '__main__': unittest.main()
