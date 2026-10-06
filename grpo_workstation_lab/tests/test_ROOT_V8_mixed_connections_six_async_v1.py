"""Mixed owned parent command, proof order and inverse lifecycle checks; no GPU."""
import ast
import builtins
from contextlib import redirect_stdout
import inspect
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'orchestration'), str(G / 'tests')]
import launch_ROOT_V8_mixed_connections_six_async_v1 as parent
import test_V8_eight_stream_fixed_six_calibration_v1 as helpers


class Checks(unittest.TestCase):
    def packet(self):
        return {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0, 'source_sha256': {},
            'worker_preparation': {'path': '/tmp/CPU-worker-fixture.json', 'sha256': '0' * 64}}

    def test_actual_build_command_identity_caps_and_default_main_no_Torch(self):
        with patch.multiple(parent, READY=Path(parent.__file__), READY_SHA=None, PEER=None, PEER_SHA=None), \
                patch.object(parent.c, 'checked', return_value=self.packet()):
            manifest, entry = parent.build()
            with patch.object(sys, 'argv', [parent.__file__]), patch.object(parent, 'execute') as execute, \
                    patch('builtins.__import__', helpers.no_torch), redirect_stdout(io.StringIO()) as out:
                parent.main()
        execute.assert_not_called(); self.assertEqual(json.loads(out.getvalue())['status'], 'CPU_dry_only')
        self.assertEqual(manifest['kind'], 'ROOT_V8_mixed_connections_fixed_six_async_manifest_v1')
        self.assertEqual(manifest['id'], 'V8MIXEDCONNECTIONSSIXASYNCV1')
        self.assertEqual(manifest['unit'], 'grpo-lab-v8mixedconnectionssixasyncv1.service')
        self.assertEqual(manifest['compute_connections_by_physical_rank'], [8, 8, 32, 32, 32, 8])
        self.assertEqual(manifest['command'][-len(entry):], entry)
        self.assertEqual(entry[1], str(parent.LEAF)); self.assertEqual(entry[-2:], ['--port', '29858'])
        self.assertNotIn('--arm', entry)
        for value in ('QAT_LAB_GPU_LEASE=1', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
                'CUDA_DEVICE_MAX_CONNECTIONS=8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS=8',
                'PYTORCH_ALLOC_CONF=backend:cudaMallocAsync', 'PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync'):
            self.assertEqual(manifest['command'].count(value), 1)
        self.assertEqual(manifest['resource_request'], {**parent.leaf.RESOURCE,
            'artifact_root': str(parent.O), 'gpu_uuids': list(parent.leaf.UUIDS)})
        self.assertEqual(manifest['component_contract']['diagnostic_torch_reserved_bytes'], 12 * 2**30)
        self.assertEqual([row['sha256'] for row in manifest['preceding_closed_proofs']],
            [parent.PRECEDING_SHA, parent.CONTROLS_SHA, parent.READOUT_SHA])
        with patch.object(sys, 'argv', [parent.__file__, '--execute']), patch.object(parent, 'build') as build:
            with self.assertRaisesRegex(RuntimeError, 'Exact preparation'): parent.main()
        build.assert_not_called(); self.assertNotIn('torch', sys.modules)

    def test_actual_closed_proofs_and_invalid_control_reject_before_resources(self):
        self.assertEqual(parent.preceding_proofs()['status'], 'pass')
        checked = parent.c.checked
        def wrong(path, sha):
            row = checked(path, sha)
            return {**row, 'status': 'failed'} if path == parent.CONTROLS else row
        with patch.object(parent.c, 'checked', wrong), patch.object(parent.c, 'live_preflight') as live:
            with self.assertRaisesRegex(RuntimeError, 'three cold owned'): parent.execute({}, [])
        live.assert_not_called(); self.assertNotIn('torch', sys.modules)

    def test_inverse_original_lifecycle_raw_guard_globals_and_mixed_validation(self):
        self.assertIs(parent._validate_original.__code__, parent.previous.validate_component_rank.__code__)
        tree = ast.parse(ast.unparse(parent._execute_tree)); body = tree.body[0].body
        original = ast.parse(inspect.getsource(parent.previous.execute))
        body[:1] = original.body[0].body[:3]
        body[:] = [node for node in body if ast.unparse(node) != 'validate_connection_result(result)']
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'V8_mixed_connections_fixed_six_async_component_result_v1':
                node.value = 'V8_thirtytwo_stream_fixed_six_async_component_result_v1'
            elif isinstance(node, ast.Constant) and node.value == 'preceding_closed_full_cycle_qualification':
                node.value = 'preceding_closed_MLP'
        self.assertEqual(ast.dump(tree), ast.dump(original))
        for value in vars(parent).values():
            if inspect.isfunction(value):
                self.assertFalse(helpers.global_loads(value.__code__) - value.__globals__.keys() - vars(builtins).keys(), value.__name__)
        for rank in (None, *range(6)):
            parent.validate_connection_result({'connection_arm': 'mixed',
                'CUDA_connection_environment_before_Torch': parent.leaf.expected_environment(rank)}, rank)
        with self.assertRaises(RuntimeError):
            parent.validate_connection_result({'connection_arm': 'mixed',
                'CUDA_connection_environment_before_Torch': parent.leaf.expected_environment(0)}, 3)
        with self.assertRaises(RuntimeError):
            parent.validate_connection_result({'connection_arm': 'mixed',
                'CUDA_connection_environment_before_Torch': parent.leaf.expected_environment(3)})


if __name__ == '__main__':
    unittest.main()
