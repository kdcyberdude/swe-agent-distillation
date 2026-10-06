"""Distinct-owner native audit fixtures; stdlib-only, no actual payload/live reads."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import native_CURRENT_candidate_audit_provenance_gate_v1 as shim
import native_CURRENT_shared_MLP_stream_update_v2 as entry


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True); path.write_text(json.dumps(value))
    return {'path': str(path), 'sha256': shim.core.sha(path)}


def bundle(folder):
    root = Path(folder); source = {'CPU_fixture_source.py': 'a' * 64}
    core = write(root / 'CPU_core.json', {'source_sha256': source})
    scalar = {'kind': 'resum_grpo_native_current_all_action_audit_v1', 'calls': 140, 'actions': 48238,
        'nonempty_compaction_intervals': 12, 'strict_native_current_behavior_parity_passed': True,
        'mean_abs_error': 0., 'max_abs_error': 0., 'mean_limit': .02, 'max_limit': .10, 'scope': 'CPU_fixture_native_scope'}
    segments = {}; index = 0
    for rank, count in enumerate(shim.COUNTS):
        values = []
        for segment in range(count):
            actions = 344 if index < 62 else 345; index += 1
            values.append({'rollout_id': 'CPU_rollout_' + str(rank), 'segment_index': segment,
                'resum_segment_index': 0, 'advantage': 1., 'positions': list(range(actions)),
                'current_logprobs': [-1.5] * actions, 'behavior_logprobs': [-1.5] * actions})
        segments[str(rank)] = values
    manifests = {}; owners = {}; parities = {}; paths = {}
    for arm in ('baseline', 'candidate'):
        artifact = root / arm; paths[arm] = artifact
        owner = {'unit': 'CPU_' + arm + '.service', 'invocation_id': ('b' if arm == 'baseline' else 'c') * 32}
        contract = {'controlled_CURRENT_execution': {'arm': arm, 'source_packet': core}, 'CPU_fixture_numeric': 1}
        parity = {**scalar, 'audit_receipts': {str(rank): write(artifact / 'updated_initial_behavior_audit' / f'audit-rank{rank}.json',
            {'kind': 'resum_grpo_native_current_all_action_audit_rank_v1', 'rank': rank, 'source_sha256': source,
                'runtime_contract': contract, 'metrics': scalar, 'raw_segments': segments[str(rank)]}) for rank in range(6)}}
        manifest = {'unit': owner['unit'], 'runtime_contract': contract, 'resource_request': {'artifact_root': str(artifact)}}
        owners[arm] = write(artifact / 'parent_owned_v1.json', owner)
        manifests[arm] = write(artifact / 'manifest.json', manifest); parities[arm] = parity
    before = {str(rank): write(paths['baseline'] / 'baseline/preclip' / f'preclip-rank{rank}.json',
        {'kind': 'native_CURRENT_shared_MLP_stream_preclip_rank_v1', 'rank': rank, 'arm': 'baseline',
            'source_sha256': source, 'runtime_contract': shim.core.checked(manifests['baseline'])['runtime_contract'],
            'invocation_id': 'b' * 32, 'manifest_sha256': manifests['baseline']['sha256'], 'parity': parities['baseline']}) for rank in range(6)}
    terminal = write(paths['baseline'] / 'terminal.json', {'original_owner': shim.core.checked(owners['baseline']),
        'actual_terminal': {'state': 'inactive', 'main_pid': 0}})
    closure = write(paths['baseline'] / 'closure.json', {'kind': 'ROOT_actual_CURRENT_baseline_before_candidate_v1', 'status': 'pass',
        'source_sha256': source, 'manifest': manifests['baseline'], 'owner': owners['baseline'], 'terminal': terminal,
        'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True, 'raw_gradients_rehashed': True, 'all6_preclip': before})
    candidate_manifest = shim.core.checked(manifests['candidate'])
    candidate_manifest['original_CURRENT_baseline_closure'] = closure
    runtime = SimpleNamespace(manifest=candidate_manifest, args=SimpleNamespace(runtime_manifest=Path(manifests['candidate']['path'])))
    output = {'source_sha256': source, 'runtime_contract': candidate_manifest['runtime_contract'],
        'invocation_id': 'c' * 32, 'parity': parities['candidate']}
    return core, runtime, output, parities, paths


class CPU(unittest.TestCase):
    def setUp(self): self.assertNotIn('torch', sys.modules)

    def test_only_one_original_fields_constant_changed(self):
        original = shim.core.CurrentRuntime.before_clip.__code__; changed = shim._original_after_audit.__code__
        self.assertEqual(original.co_code, changed.co_code)
        differences = [(a, b) for a, b in zip(original.co_consts, changed.co_consts) if a != b]
        self.assertEqual(differences, [(shim.FIELDS, tuple(value for value in shim.FIELDS if value != 'parity'))])
        self.assertIs(shim._original_after_audit.__globals__, shim.core.CurrentRuntime.before_clip.__globals__)

    def test_actual_distinct_owner_paths_and_sha_compare_complete_semantics(self):
        with tempfile.TemporaryDirectory() as folder:
            core, runtime, output, parities, _ = bundle(folder)
            self.assertNotEqual(parities['baseline'], parities['candidate'])  # Reproduces original inevitable refusal.
            original = copy.deepcopy(output)
            with patch.object(shim, 'CORE', core): result = shim.compare_audits(runtime, output)
            self.assertTrue(result['all140_native_calls_and48238_actions_exact'])
            self.assertEqual(output, original)  # Every original provenance ref remains intact.

    def test_wrong_ref_hash_source_runtime_and_raw_value_refuse(self):
        for field in ('sha', 'source', 'runtime', 'current', 'positions'):
            with self.subTest(field=field), tempfile.TemporaryDirectory() as folder:
                core, runtime, output, _, _ = bundle(folder)
                spec = output['parity']['audit_receipts']['2']; audit = shim.core.checked(spec)
                if field == 'sha': spec['sha256'] = '0' * 64
                else:
                    if field == 'source': audit['source_sha256'] = {'wrong': 'source'}
                    if field == 'runtime': audit['runtime_contract']['CPU_fixture_numeric'] = 2
                    if field == 'current': audit['raw_segments'][0]['current_logprobs'][0] -= .001
                    if field == 'positions': audit['raw_segments'][0]['positions'].pop()
                    output['parity']['audit_receipts']['2'] = write(Path(spec['path']), audit)
                with patch.object(shim, 'CORE', core), self.assertRaises(ValueError): shim.compare_audits(runtime, output)

    def test_collective_audit_refusal_persists_then_never_delegates_or_steps(self):
        with tempfile.TemporaryDirectory() as folder:
            core, data, output, _, paths = bundle(folder)
            output['parity']['actions'] -= 1
            instance = object.__new__(shim.CandidateRuntime); instance.manifest = data.manifest; instance.args = data.args
            instance.closed = True; instance.gated = False; instance._step = lambda *a: self.fail('Step forbidden')
            instance.namespace = {'_OPTIMIZER_STEPS': 0, 'torch': SimpleNamespace(tensor=lambda value, device: SimpleNamespace(item=lambda: value)),
                'dist': SimpleNamespace(get_rank=lambda: 0, all_reduce=lambda *a, **k: None, ReduceOp=SimpleNamespace(MIN='MIN'))}
            side = {'CPU_fixture_sidecar': True}
            atomic = SimpleNamespace(atomic_new_json=lambda path, row: write(path, row))
            with patch.dict(sys.modules, {'learner_suffix_discriminator_v2': atomic}), patch.object(shim, 'CORE', core), \
                    patch.object(shim, 'metadata_gate', return_value=side), patch.object(shim, '_original_after_audit') as delegate:
                with self.assertRaisesRegex(ValueError, 'mismatch preserved'):
                    instance.before_clip(None, None, 'CPU_fixture_device', output, instance.args)
                delegate.assert_not_called()
            receipt = json.loads((paths['candidate'] / 'candidate/preclip/native-audit-provenance-rank0.json').read_text())
            self.assertEqual(receipt['status'], 'refused'); self.assertFalse(instance.gated)
            with self.assertRaisesRegex(ValueError, 'raw-gradient gate'): instance.step(None, None)

    def test_runtime_marker_is_declared_metadata_only_and_does_not_mutate_contract(self):
        declaration = {'kind': shim.KIND, 'comparison': shim.POLICY, 'immutable_numeric_core_source_packet': shim.CORE,
            'source_packet': {'path': str(shim.PACKET), 'sha256': 'a' * 64}, 'independent_review': {'path': '/CPU_fixture_peer', 'sha256': 'b' * 64}}
        contract = {'kind': 'ORIGINAL_CURRENT_kind', 'CPU_fixture_numeric': 1,
            'controlled_CURRENT_execution': {'source_packet': shim.CORE, 'arm': 'candidate'}}
        original = copy.deepcopy(contract); result = shim.augment_runtime_contract(contract, {'metadata_sidecar_provenance': declaration})
        self.assertEqual(contract, original)
        self.assertEqual(result['controlled_CURRENT_execution']['metadata_gate'], declaration)
        result['controlled_CURRENT_execution'].pop('metadata_gate'); self.assertEqual(result, original)

    def test_private_runtime_binding_and_dry_entry_no_global_patch(self):
        original_class = shim.core.CurrentRuntime
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'rollouts.json'; path.write_text(json.dumps([{'segments': [{'input_ids': [1] * 8768}]}]))
            args = SimpleNamespace(rollouts=path, controlled_arm='candidate', execute=False, preflight=False)
            with patch.dict(sys.modules, {'native_CURRENT_candidate_audit_provenance_gate_v1': None}):
                self.assertTrue(entry.run(args)['whole_original_fallback'])
        self.assertIs(shim.core.CurrentRuntime, original_class)

    def test_actual_private_cpu_ready_resolves_subclass_before_original_run(self):
        original_class = shim.core.CurrentRuntime
        def CPU_only_ready(args, manifest, selected, *, persisted_compatibility):
            return None, {'bound_runtime_class': CurrentRuntime.__name__, 'CUDA_initialized': False}, None
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'manifest.json'; path.write_text(json.dumps({'source_sha256': {'CPU_fixture': 'a'}}))
            args = SimpleNamespace(runtime_manifest=path, preflight=True)
            with patch.object(shim, 'source_gate', return_value={'source_sha256': {'CPU_fixture': 'a'}}), \
                    patch.object(shim.core, '_cpu_ready', CPU_only_ready):
                ready = shim.run(args, {})
            self.assertEqual(ready['bound_runtime_class'], 'CandidateRuntime')
        self.assertIs(shim.core.CurrentRuntime, original_class)

    def test_actual_typed_source_gate_rejects_wrong_review_and_binds_new_files(self):
        with tempfile.TemporaryDirectory(dir=LAB) as folder:
            root = Path(folder); packet_path = root / 'CPU_packet.json'
            files = [Path(shim.__file__), Path(entry.__file__)]
            sources = {str(path.relative_to(shim.ROOT)): shim.core.sha(path) for path in files}
            payload = {'kind': 'native_CURRENT_candidate_audit_provenance_gate_v1_CPU_readiness',
                'status': 'pass_CPU_source_scope_only', 'immutable_numeric_core_source_packet': shim.CORE,
                'source_sha256': sources}
            packet = write(packet_path, payload)
            review = write(root / 'CPU_peer.json', {'kind': 'native_CURRENT_candidate_audit_provenance_gate_v1_independent_source_review',
                'status': 'pass_CPU_source_scope_only', 'independent_review': True, 'reviewed_packet': packet, 'source_sha256': sources})
            side = {'kind': shim.KIND, 'comparison': shim.POLICY, 'immutable_numeric_core_source_packet': shim.CORE,
                'source_packet': packet, 'independent_review': review}
            with patch.object(shim, 'PACKET', packet_path):
                result = shim.source_gate({'metadata_sidecar_provenance': side})
                self.assertTrue(set(sources) <= set(result['source_sha256']))
                bad = shim.core.checked(review); bad['independent_review'] = False
                side['independent_review'] = write(Path(review['path']), bad)
                with self.assertRaisesRegex(ValueError, 'independently reviewed'):
                    shim.source_gate({'metadata_sidecar_provenance': side})


if __name__ == '__main__': unittest.main()
