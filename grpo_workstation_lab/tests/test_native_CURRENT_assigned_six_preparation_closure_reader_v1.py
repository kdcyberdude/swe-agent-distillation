"""Focused stdlib fixtures: no runtime, real FD, Torch or payload access."""
import ast
import copy
import inspect
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters')]
import root_close_native_CURRENT_assigned_six_preparation_cycle_v1 as close
import root_verify_actual_native_CURRENT_assigned_six_preparation_cycle_v1 as reader


def fixture():
    artifact = LAB / 'experiments' / close.assigned.IDENT
    owner = {'main_pid': 999, 'unit': 'fixture.service', 'control_group': '/fixture',
             'invocation_id': 'a' * 32}
    digest = 'a' * 64
    ref = lambda name: {'path': str(artifact / name), 'sha256': digest}
    plan_ref = ref('plan.json')
    names = [f'dense{i}' for i in range(410)] + [f'packed{i}' for i in range(480)]
    expected = dict.fromkeys(names, digest)
    plan = {'layout': dict.fromkeys(names, ['dense', 0, 2]),
            'descriptors': dict.fromkeys(names, {'shape': [1, 1], 'stride': [1, 1], 'dtype': 'bfloat16'})}
    selected = [{'layers': [rank], 'ranges': {name: plan['layout'][name] for name in names[rank::6]}}
                for rank in range(6)]
    builds = {'dense': ref('dense-build.json'), 'packed': ref('packed-build.json')}
    common = {'source_sha256': {'fixture.py': digest}, 'owner': owner, 'manifest_sha256': digest,
        'plan': plan_ref, 'fd_links': {'dense': {'path': '/fixture/fd1', 'fstat': [1, 1, 2]},
                                    'packed': {'path': '/fixture/fd2', 'fstat': [1, 2, 2]}},
        'all_four_seals': True, 'writers': [ref(f'rank-{rank}.json') for rank in range(6)]}
    ready = {**copy.deepcopy(common), 'kind': 'shared_frozen_assigned_six_READY_v1',
             'post_seal': ref('assigned_six_post_seal_v1.json')}
    post = {**copy.deepcopy(common), 'kind': 'shared_frozen_assigned_six_POSTSEAL_v1',
        'expected_build_receipts': builds, 'tensor_sha256': expected,
        'descriptors': plan['descriptors'], 'all_writers_exited': True, 'post_seal_hashes_exact': True}
    manifest = {'id': close.assigned.IDENT, 'unit': owner['unit'], 'source_sha256': common['source_sha256'],
        'resource_request': {'artifact_root': str(artifact)}, 'shared_backing_ready_path': str(artifact / 'assigned_six_READY_v1.json'),
        'shared_backing_plan': plan_ref, 'assigned_preparation': {'fixture': 'checked_elsewhere'},
        'fresh_execution_profile': 'separate_ROOT_original_factory25_storage_COMMON_no_shared_backing'}
    released = {'owner': owner, 'owned_children_gone': True, 'fresh_profile': manifest['fresh_execution_profile'],
        'assigned_preparation': manifest['assigned_preparation'], 'all_parent_readers_and_FDs_released': True,
        'end': {'UTC': 'fixture', 'time_ns': 1, 'monotonic_ns': 1}}
    rows = []; started = []
    for rank in range(6):
        epoch = {'rank': rank, 'pid': 100 + rank, 'start_ticks': 1000 + rank,
                 'manifest_sha256': digest, 'control_group': owner['control_group'], 'invocation_id': owner['invocation_id']}
        started.append(epoch)
        ranges = selected[rank]['ranges']
        rows.append({'kind': close.assigned.WRITER_KIND, 'status': 'pass', 'rank': rank, 'physical_index': rank,
            'GPU_uuid': f'uuid{rank}', 'actual_GPU': {'uuid': f'uuid{rank}'}, 'writer': epoch,
            'owner': owner, 'manifest_sha256': digest, 'source_sha256': common['source_sha256'], 'plan': plan_ref,
            'assigned_layers': selected[rank]['layers'], 'assigned_ranges': ranges,
            'descriptors': {name: plan['descriptors'][name] for name in ranges},
            'original_bytes_equal': True, 'writable_aliases_released': True, 'mappings_closed': True,
            'caches_empty': True, 'both_branches_joined': True, 'optimizer_steps': 0,
            'allocator_backend': 'cudaMallocAsync', 'torch_peak_allocated_device_bytes': 1,
            'torch_peak_reserved_device_bytes': 2,
            'CUDA_connection_environment_before_Torch': {'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'},
            'dense_tensor_sha256': {name: digest for name in ranges if name.startswith('dense')},
            'packed_tensor_sha256': {name: digest for name in ranges if name.startswith('packed')}})
    records = {str(artifact / 'assigned_six_READY_v1.json'): ready, ready['post_seal']['path']: post,
               plan_ref['path']: plan, builds['dense']['path']: {'raw_hashes': {'tensor_sha256': {k: v for k, v in expected.items() if k.startswith('dense')}}},
               builds['packed']['path']: {'raw_hashes': {'tensor_sha256': {k: v for k, v in expected.items() if k.startswith('packed')}}}}
    records.update({ref(f'rank-{rank}.json')['path']: row for rank, row in enumerate(rows)})
    def complete(assignment, dense, packed, hashes):
        close.require(set(dense).isdisjoint(packed) and {**dense, **packed} == hashes
                      and set(hashes) == set(assignment['ranges']), 'Complete assigned hash maps required')
    namespace = {**close.closed_ready_gate.__globals__, 'checked': lambda spec: records[spec['path']],
        'sha': lambda _: digest, '_writer_epoch_gone': lambda _: True,
        '__creator': SimpleNamespace(PLAN_REF=plan_ref, EXPECTED_BUILD_RECEIPTS=builds,
            assignment=lambda _, rank: selected[rank], require_complete=complete),
        '__configuration': SimpleNamespace(UUIDS=[f'uuid{rank}' for rank in range(6)])}
    gate = FunctionType(close.closed_ready_gate.__code__, namespace,
                        argdefs=close.closed_ready_gate.__defaults__)
    def run():
        with patch.object(Path, 'exists', return_value=True), patch.object(Path, 'read_text',
                side_effect=lambda path, *a, **k: json.dumps(started[int(path.name.split('-')[-1].split('.')[0])]), autospec=True):
            return gate(manifest, owner)
    return artifact, manifest, owner, ready, post, rows, released, run


class CPU(unittest.TestCase):
    def setUp(self): self.assertNotIn('torch', sys.modules)

    def test_complete_closed_metadata_and_preStep_witness(self):
        _, manifest, owner, ready, _, _, released, run = fixture()
        ref, actual = run(); self.assertEqual(actual, ready)
        witness = close.require_release_and_witness(manifest, owner, ref, ready, released)
        close.require_release_and_witness(manifest, owner, ref, ready, released, witness)

    def test_false_partial_postseal_and_writer_refusal(self):
        for change in (lambda f: f[4].update(post_seal_hashes_exact=False),
                       lambda f: f[4]['tensor_sha256'].pop('dense0'),
                       lambda f: f[4]['writers'].pop(),
                       lambda f: f[5][2].update(status='failed'),
                       lambda f: f[5][2].update(writable_aliases_released=False),
                       lambda f: f[5][2].update(torch_peak_reserved_device_bytes=8 * 2**30 + 1),
                       lambda f: f[5][2]['dense_tensor_sha256'].clear()):
            values = fixture(); change(values)
            with self.assertRaises(RuntimeError): values[-1]()

    def test_missing_region_or_false_release_or_witness_field_refused(self):
        for change in (lambda f: f[6].update(all_parent_readers_and_FDs_released=False),
                       lambda f: f[3]['fd_links'].pop('packed'),
                       lambda f: f[6].update(owned_children_gone=False)):
            values = fixture(); change(values)
            with self.assertRaises(RuntimeError):
                close.require_release_and_witness(values[1], values[2], {'path': 'fixture', 'sha256': 'a'}, values[3], values[6])
        values = fixture(); witness = close.require_release_and_witness(values[1], values[2], {}, values[3], values[6])
        witness['reader_dense_payload_ranges_rehashed'] = 1
        with self.assertRaises(RuntimeError):
            close.require_release_and_witness(values[1], values[2], {}, values[3], values[6], witness)

    def test_writer_epoch_and_default_no_actions(self):
        _, _, _, ready, _, rows, _, _ = fixture()
        refs = ready['writers']; values = {ref['path']: row for ref, row in zip(refs, rows)}
        with patch.object(close, 'checked', side_effect=lambda ref: values[ref['path']]):
            close.require_writer_epochs_gone(SimpleNamespace(start_ticks=lambda _: None), {'writers': refs})
            with self.assertRaisesRegex(RuntimeError, 'epoch remains'):
                close.require_writer_epochs_gone(SimpleNamespace(start_ticks=lambda pid: pid + 900), {'writers': refs})
        with patch.object(close, 'execute') as execute:
            row = close.main(['--artifact', str(close.LAB / 'experiments' / close.assigned.IDENT)])
            self.assertFalse(row['qualification_claimed']); execute.assert_not_called()

    def test_exact_inverse_unchanged_execute_and_ready_numeric_guards(self):
        original = ast.parse(inspect.getsource(vars(close)['__close_original'].execute))
        restored = copy.deepcopy(close._execute_tree)
        for target in ast.walk(restored):
            if isinstance(target, ast.If) and ast.unparse(target.test) == "arm == 'candidate'":
                original_if = next(node for node in ast.walk(original) if isinstance(node, ast.If)
                                   and ast.unparse(node.test) == "arm == 'candidate'")
                target.body = copy.deepcopy(original_if.body)
            elif isinstance(target, ast.Dict):
                keep = [(k, v) for k, v in zip(target.keys, target.values)
                        if not (isinstance(k, ast.Constant) and k.value == 'assigned_preparation_closed')]
                target.keys, target.values = [k for k, _ in keep], [v for _, v in keep]
        self.assertEqual(ast.dump(original, include_attributes=False), ast.dump(restored, include_attributes=False))
        self.assertNotIn('shared_gpu_builder_owned_v1', ast.unparse(close._execute_tree))
        original_ready = ast.parse(inspect.getsource(close.assigned.ready_gate))
        original_ready.body[0].name = 'closed_ready_gate'
        loop = next(node for node in original_ready.body[0].body if isinstance(node, ast.For)
                    and ast.unparse(node.iter) == "ready['fd_links'].items()")
        original_ready.body[0].body.remove(loop)
        self.assertEqual(ast.dump(original_ready, include_attributes=False), ast.dump(close._ready_tree, include_attributes=False))

    def test_semantic_strip_only_qualified_preparation_not_extra_math(self):
        descriptor = {'fixture': True}
        runtime = {'controlled_CURRENT_execution': {'assigned_preparation': descriptor, 'math_change': 'forbidden'}}
        with patch.object(reader.support, 'assigned_preparation_gate',
                return_value={'descriptor': descriptor, 'POSTSEAL_single_parent_hash_authorized': True}) as gate, \
                patch.object(reader._previous, 'semantic_runtime', side_effect=lambda value, _: value):
            value = reader.semantic_runtime(runtime, 'candidate')
            self.assertNotIn('assigned_preparation', value['controlled_CURRENT_execution'])
            self.assertEqual(value['controlled_CURRENT_execution']['math_change'], 'forbidden')
            self.assertIn('assigned_preparation', runtime['controlled_CURRENT_execution']); gate.assert_called_once()
        with patch.object(reader.support, 'assigned_preparation_gate',
                return_value={'descriptor': descriptor, 'POSTSEAL_single_parent_hash_authorized': False}):
            with self.assertRaises(ValueError): reader.semantic_runtime(runtime, 'candidate')
        with self.assertRaises(ValueError): reader.semantic_runtime(runtime, 'baseline')

    def test_original_pair_predicate_rejects_added_math_and_default_reader_is_dry(self):
        original = ast.parse(inspect.getsource(vars(reader)['__reader_original'].verify))
        body = original.body[0].body
        index = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
                     and ast.unparse(node).startswith('left = semantic_runtime('))
        tree = ast.Module(body=[ast.FunctionDef(name='pair_contract',
            args=ast.arguments(posonlyargs=[], args=[ast.arg(arg='baseline'), ast.arg(arg='candidate')],
                               kwonlyargs=[], kw_defaults=[], defaults=[]),
            body=copy.deepcopy(body[index:index + 4]), decorator_list=[])], type_ignores=[])
        namespace = {'semantic_runtime': reader.semantic_runtime, 'require': reader.require, 'COMMON': {}}
        exec(compile(ast.fix_missing_locations(tree), '<original-runtime-pair-predicate>', 'exec'), namespace)
        descriptor = {'fixture': True}
        baseline = {'manifest': {'runtime_contract': {'controlled_CURRENT_execution': {}}},
                    'metadata': {'contract': {}}}
        candidate = copy.deepcopy(baseline)
        candidate['manifest']['runtime_contract']['controlled_CURRENT_execution'].update(
            assigned_preparation=descriptor, metadata_gate={'original': 'sidecar'})
        with patch.object(reader.support, 'assigned_preparation_gate',
                return_value={'descriptor': descriptor, 'POSTSEAL_single_parent_hash_authorized': True}), \
                patch.object(reader._previous, 'semantic_runtime', side_effect=lambda value, _: value):
            namespace['pair_contract'](baseline, candidate)
            candidate['manifest']['runtime_contract']['controlled_CURRENT_execution']['math_change'] = 'forbidden'
            with self.assertRaisesRegex(ValueError, 'immutable690'):
                namespace['pair_contract'](baseline, candidate)
        with patch.object(reader, 'verify') as verify:
            result = reader.main([])
            self.assertFalse(result['qualification_claimed']); verify.assert_not_called()


if __name__ == '__main__': unittest.main()
