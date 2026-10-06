"""Six focused CPU checks of the local binding; reused numeric code is unchanged."""
import ast
import copy
import inspect
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import FunctionType
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import V8_local8767_profile_component_v1 as probe
import launch_V8_local8767_profile_parent_v1 as parent
import test_V8_global8767_profile_v1 as prior_checks


class LocalChecks(unittest.TestCase):
    def setUp(self):
        import torch
        self.assertEqual(os.environ.get('CUDA_VISIBLE_DEVICES'), '')
        self.assertFalse(torch.cuda.is_initialized())

    def test_inverse_original_timed_bodies_and_replay(self):
        for name in ('preflight', 'run_component'):
            original = probe.old.derived_tree(name)
            tree = copy.deepcopy(probe.derived_tree(name))
            geometry = next((node for node in ast.walk(original) if isinstance(node, ast.Call)
                and ast.unparse(node).startswith('shared.require((geometry[')), None)
            shapes = next((node.value for node in ast.walk(original) if isinstance(node, ast.Assign)
                and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'shapes'), None)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and node.value == 29822: node.value = 29818
                elif isinstance(node, ast.Constant) and node.value == '--master-port=29822': node.value = '--master-port=29818'
                elif isinstance(node, ast.Call) and ast.unparse(node).startswith('shared.require((geometry['): node.args = copy.deepcopy(geometry.args)
                elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'shapes': node.value = copy.deepcopy(shapes)
                elif isinstance(node, ast.Compare) and ast.unparse(node) == "readout['kv_flushes'] == 16": node.comparators[0].value = 8
            self.assertEqual(ast.dump(tree), ast.dump(original))
        tree, original = probe.replay_tree(), ast.parse(inspect.getsource(probe.old.profile_baseline_replay))
        metadata = next(value for node in ast.walk(original) if isinstance(node, ast.Dict)
            for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant) and key.value == 'source_bound_shape_metadata')
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'original_V8_local_8767_untimed_operator_summary_v1': node.value = 'original_V8_8767_untimed_operator_summary_v1'
            elif isinstance(node, ast.Dict):
                for index, key in enumerate(node.keys):
                    if isinstance(key, ast.Constant) and key.value == 'source_bound_shape_metadata': node.values[index] = copy.deepcopy(metadata)
        self.assertEqual(ast.dump(tree), ast.dump(original))
        self.assertIs(probe.measured, probe.old.measured)
        self.assertIs(probe.run.__code__, probe.control.run.__code__)
        self.assertIs(probe.run.__globals__['_run'], probe.run_component)
        for callback in (probe.preflight, probe.execution_gate, probe.memory_snapshot, probe.profile_baseline_replay):
            self.assertIs(callback.__globals__, vars(probe))

    def _preflight(self, config):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'config.json'; path.write_text(json.dumps(config))
            with patch.object(probe.shared, 'digest', side_effect=lambda p: config['source_sha256'][str(Path(p).relative_to(probe.ROOT))]), patch.object(probe.shared, 'model_identity'):
                return probe.preflight(path)

    def test_local_contract_geometry_and_wrong_bindings(self):
        config = json.loads(probe.CONFIG.read_text()); manifest, _ = self._preflight(config)
        self.assertEqual(manifest['component_contract'], probe.CONTRACT)
        self.assertEqual(probe.CASE, {'rank': 0, 'layer_type': 'sliding_attention', 'length': 8767,
            'query_heads': 32, 'kv_heads': 16, 'dimension': 256, 'window': 1024})
        self.assertEqual(config['resource_request']['ports'], [29822])
        self.assertEqual(config['command'][-3:], ['--profile', '--manifest', str(probe.OUT / 'manifest.json')])
        for field, value in (('dimension', 512), ('window', None), ('kv_heads', 4)):
            bad = copy.deepcopy(config); bad['component_contract']['cases'][0][field] = value
            with self.assertRaises(RuntimeError): self._preflight(bad)

    def test_original_local_add_order_and_transfer_model(self):
        self.assertEqual(probe.previous.addition_order(probe.CASE, True), probe.previous.addition_order(probe.CASE, False))
        traffic = probe.previous.transfer_model(probe.CASE)
        self.assertEqual(traffic['baseline_KV_D2H_flushes_from_exact_loop_shapes'], 144)
        self.assertEqual(traffic['candidate_expected_KV_D2H_flushes'], 16)
        self.assertEqual(traffic['largest_accumulator_bytes'], 35909632)
        self.assertEqual(traffic['candidate_expected_KV_D2H_bytes'], 287277056)
        self.assertEqual(probe.SHAPES['dK'], (1, 16, 8767, 256))
        self.assertEqual(probe.ORDER, probe.old.ORDER)

    def test_default_off_parent_and_child_callbacks(self):
        with patch.object(sys, 'argv', ['child']), patch.object(probe, 'run', side_effect=AssertionError('runtime')), patch('sys.stdout', new_callable=io.StringIO) as output:
            probe.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
        self.assertIs(probe.main.__globals__, vars(probe))
        self.assertIs(parent.main.__globals__, vars(parent))
        self.assertEqual(parent.live_preflight.__globals__['O'], probe.OUT)
        with patch.object(sys, 'argv', ['parent']), patch.object(parent, 'build', return_value={'id': probe.IDENT, 'resource_request': {}}), patch.object(parent, 'live_preflight', side_effect=AssertionError('resource')), patch('sys.stdout', new_callable=io.StringIO) as output:
            parent.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])

    def test_reused_tiny_mocked_replay_exact_bytes_and_caps(self):
        replay = FunctionType(prior_checks.ProfilingChecks._mocked_replay.__code__,
            {**prior_checks.ProfilingChecks._mocked_replay.__globals__, 'probe': probe},
            argdefs=prior_checks.ProfilingChecks._mocked_replay.__defaults__)
        written = []; old_write = probe.shared.new_json
        def record(path, row):
            written.append(row); return old_write(path, row)
        with patch.object(probe.shared, 'new_json', side_effect=record):
            self.assertTrue(replay(self)['strict_bytes_pass'])
        self.assertEqual(written[-1]['source_bound_shape_metadata']['dK'], [1, 16, 8767, 256])
        self.assertFalse(replay(self, negative_zero=True)['strict_bytes_pass'])
        with self.assertRaises(RuntimeError): replay(self, cap=1)

    def test_typed_ROOT_source_gate_cannot_reuse_global_as_local(self):
        packet = {'source_sha256': {'fixture': 'a'}}
        review = {'kind': 'V8_local8767_profile_v1_ROOT_source_check', 'status': 'pass_CPU_source_scope_only',
            'root_source_second_look': True, 'source_sha256': packet['source_sha256'],
            'reviewed_packet': {'path': str(parent.PACKET), 'sha256': 'exact'}}
        with patch.object(parent.controls, 'load', side_effect=lambda path: packet if Path(path) == parent.PACKET else review), patch.object(parent.p, 'sha', return_value='exact'):
            parent.root_source_check({'path': '/tmp/fixture', 'sha256': 'exact'})
            review['kind'] = 'V8_global8767_profile_v1_ROOT_source_check'
            with self.assertRaises(RuntimeError): parent.root_source_check({'path': '/tmp/fixture', 'sha256': 'exact'})

if __name__ == '__main__': unittest.main()
