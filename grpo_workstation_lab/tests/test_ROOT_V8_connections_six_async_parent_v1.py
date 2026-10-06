"""Focused connection-parent protocol checks; no Torch, resources or services."""
import ast
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import launch_ROOT_V8_connections_six_async_v1 as parent


class Check(unittest.TestCase):
    def setUp(self):
        self.assertNotIn('torch', sys.modules)
        self.state = patch.multiple(parent, ARM='eight_before', EXPECTED_CONNECTIONS=8,
            READY=Path(parent.__file__), READY_SHA=None, PEER=None, PEER_SHA=None, PRECEDING_SHA=None)
        self.state.start()
        self.addCleanup(self.state.stop)

    def packet(self):
        return {'CPU_checks_status': 'pass', 'GPU_runtime_actions': 0, 'source_sha256': {},
            'worker_preparation': {'path': '/tmp/CPU-worker-fixture.json', 'sha256': '0' * 64}}

    def test_actual_build_all_three_exact_namespaces_commands_and_caps(self):
        for arm, (ident, expected, port) in parent.leaf.ARMS.items():
            with self.subTest(arm=arm), patch.multiple(parent, ARM=arm, EXPECTED_CONNECTIONS=expected), \
                    patch.object(parent.c, 'checked', return_value=self.packet()):
                manifest, entry = parent.build()
            self.assertEqual((manifest['id'], manifest['unit']), (ident, 'grpo-lab-' + ident.lower() + '.service'))
            self.assertEqual(manifest['resource_request']['ports'], [port])
            self.assertEqual(manifest['resource_request']['physical_gpu_indices'], list(range(6)))
            self.assertEqual(manifest['resource_request']['per_gpu_peak_vram_gib_estimate_by_index'], [13] * 6)
            self.assertEqual(manifest['resource_request']['per_gpu_reserve_gib'], 2)
            self.assertEqual(manifest['command'][-len(entry):], entry)
            self.assertEqual(entry[-4:], ['--arm', arm, '--expected-connections', str(expected)])
            self.assertIn('--port', entry); self.assertEqual(entry[entry.index('--port') + 1], str(port))
            for value in ('QAT_LAB_GPU_LEASE=1', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
                    'CUDA_DEVICE_MAX_CONNECTIONS=' + str(expected), 'CUDA_DEVICE_MAX_COPY_CONNECTIONS=8',
                    'PYTORCH_ALLOC_CONF=backend:cudaMallocAsync', 'PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync'):
                self.assertEqual(manifest['command'].count(value), 1)
            self.assertEqual(manifest['preceding_closed_full_cycle_qualification']['sha256'], None)
            self.assertTrue(manifest['preceding_closed_full_cycle_qualification']['pending_CPU_only'])
        for arm, value in (('eight_before', None), ('eight_before', 32), ('thirtytwo', 8), ('unknown', 8)):
            with patch.multiple(parent, ARM=arm, EXPECTED_CONNECTIONS=value), self.assertRaises(ValueError):
                parent.build()

    def test_actual_main_default_dry_and_missing_declarations_or_execution_proofs(self):
        with patch.object(sys, 'argv', [parent.__file__, '--arm', 'eight_before', '--expected-connections', '8']), \
                patch.object(parent.c, 'checked', return_value=self.packet()), \
                patch.object(parent, 'execute') as execute, contextlib.redirect_stdout(io.StringIO()) as out:
            parent.main()
        self.assertEqual(json.loads(out.getvalue())['status'], 'CPU_dry_only'); execute.assert_not_called()
        with patch.object(sys, 'argv', [parent.__file__, '--arm', 'eight_before']), \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit): parent.main()
        with patch.object(sys, 'argv', [parent.__file__, '--execute', '--arm', 'eight_before', '--expected-connections', '8']), \
                patch.object(parent, 'build') as build, self.assertRaises(RuntimeError): parent.main()
        build.assert_not_called()

    def test_real_preceding_json_full_cycle_closed_gate_before_resources(self):
        with patch.object(parent.c, 'live_preflight') as live, self.assertRaises(RuntimeError):
            parent.execute({}, [])
        live.assert_not_called()
        with tempfile.TemporaryDirectory() as directory:
            def save(name, value):
                path = Path(directory) / (name + '.json'); path.write_text(json.dumps(value))
                return {'path': str(path), 'sha256': parent.p.sha(path)}
            update_manifest = save('manifest', {'id': 'RESUMNATIVEK6UPDATECURRENTOUTERMLP1'})
            update = {'kind': 'ROOT_actual_CURRENT_update_natural_terminal_v1', 'status': 'pass',
                'manifest': update_manifest, 'ended_lease': {'ended': True},
                'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True}
            fresh = {'kind': 'ROOT_actual_CURRENT_original_factory_fresh_natural_terminal_v1', 'status': 'pass',
                'ended_lease': {'ended': True}, 'actual_terminal': {'unit': 'original-fresh', 'state': 'inactive', 'main_pid': 0},
                'original_worker_epochs_gone': True, 'selected_GPU_apps_absent': True, 'optimizer_steps': 0,
                'restored_updates_completed': 5, 'all6_restore_rank': {str(rank): {} for rank in range(6)}}
            def qualification():
                complete = save('complete', {'kind': 'ROOT_actual_CURRENT_matched_arm_complete_v1', 'status': 'pass',
                    'arm': 'candidate', 'all_GPU_phases_complete': True,
                    'update_closure': save('update', update), 'fresh_closure': save('fresh', fresh)})
                return save('qualified', {'kind': 'ROOT_actual_native_CURRENT_outer_MLP_cycle_qualification_v1',
                    'status': 'pass', 'actual_CURRENT_P4_group5_cycle_correctness_qualified': True,
                    'same_original_CORE_numerics_raw_gates_preserved': True,
                    'controlled_CURRENT_cycle_half_elapsed_verified': False,
                    'inputs': {'candidate': {'arm_complete': complete}}})
            proof = qualification()
            with patch.multiple(parent, PRECEDING=Path(proof['path']), PRECEDING_SHA=proof['sha256']):
                self.assertEqual(parent.preceding_full_cycle()['status'], 'pass')
            fresh['ended_lease']['ended'] = False; proof = qualification()
            with patch.multiple(parent, PRECEDING=Path(proof['path']), PRECEDING_SHA=proof['sha256']), \
                    patch.object(parent.c, 'live_preflight') as live, self.assertRaises(RuntimeError): parent.execute({}, [])
            live.assert_not_called()

    def test_original_execution_body_and_raw_validator_preserved(self):
        self.assertIs(parent._validate_original.__code__, parent.previous.validate_component_rank.__code__)
        tree = ast.parse(ast.unparse(parent._execute_tree)); body = tree.body[0].body
        original = ast.parse(parent.inspect.getsource(parent.previous.execute))
        body[:1] = original.body[0].body[:3]
        body[:] = [node for node in body if ast.unparse(node) != 'validate_connection_result(result)']
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == 'V8_connections_fixed_six_async_component_result_v1':
                node.value = 'V8_thirtytwo_stream_fixed_six_async_component_result_v1'
            elif isinstance(node, ast.Constant) and node.value == 'preceding_closed_full_cycle_qualification':
                node.value = 'preceding_closed_MLP'
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(original, include_attributes=False))
        valid = {'connection_arm': 'eight_before', 'CUDA_connection_environment_before_Torch': parent.expected_environment()}
        parent.validate_connection_result(valid)
        for field in ('CUDA_DEVICE_MAX_CONNECTIONS', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS'):
            invalid = json.loads(json.dumps(valid)); invalid['CUDA_connection_environment_before_Torch'][field] = '32'
            with self.assertRaises(RuntimeError): parent.validate_connection_result(invalid)
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
