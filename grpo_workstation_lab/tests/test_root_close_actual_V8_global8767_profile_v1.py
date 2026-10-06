"""No-runtime exact closure and saved profile-metadata checks."""
import ast
import copy
import inspect
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_V8_global8767_profile_v1 as helper


class ClosureChecks(unittest.TestCase):
    def test_default_read_free_and_missing_owner_refused(self):
        with (patch.object(sys, 'argv', ['closure']), patch.object(helper, 'load', side_effect=AssertionError('read')),
                patch.object(helper, 'close', side_effect=AssertionError('runtime')), patch('sys.stdout', new_callable=io.StringIO) as output):
            helper.main()
        self.assertTrue(json.loads(output.getvalue())['CPU_dry_only'])
        with patch.object(sys, 'argv', ['closure', '--execute']), self.assertRaises(RuntimeError): helper.main()

    def test_exact_inverse_original_natural_guards(self):
        tree = copy.deepcopy(helper._tree)
        body = tree.body[0].body
        index = next(i for i, node in enumerate(body) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'raw_links' for target in node.targets))
        old = ast.parse(inspect.getsource(helper.previous.close)); oldbody = old.body[0].body
        oldindex = next(i for i, node in enumerate(oldbody) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'raw_links' for target in node.targets))
        body[index:index + 1] = copy.deepcopy(oldbody[oldindex:oldindex + 2])
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = node.value.replace('ROOT_actual_V8_global8767_profile_component_', 'ROOT_actual_MLP_component_')
            elif isinstance(node, ast.Dict):
                pairs = [(key, value) for key, value in zip(node.keys, node.values)
                    if not isinstance(key, ast.Constant) or key.value != 'profile_artifacts']
                node.keys, node.values = map(list, zip(*pairs)) if pairs else ([], [])
        self.assertEqual(ast.dump(tree), ast.dump(old))
        self.assertIs(helper.close.__globals__['end_exact_lease'], helper.previous.end_exact_lease)
        self.assertIs(helper.close.__globals__['immutable_inputs'], helper.immutable_inputs)
        self.assertIs(helper.close.__globals__['classify'], helper.classify)
        self.assertIs(helper.close.__globals__['owned'], helper.previous.owned)

    def _rows(self):
        owner = {'invocation_id': 'a' * 32, 'control_group': '/user.slice/owned'}
        manifest = {'source_sha256': {'source': 'hash'}, 'component_contract': {'case': 'original8767'}}
        started = {'optimizer_steps': 0, 'invocation_id': owner['invocation_id'], 'manifest_sha256': 'exact',
            'source_sha256': manifest['source_sha256'], 'uuid': helper.GPU5_UUID, 'contract': manifest['component_contract'],
            'worker_pid': 42, 'worker_start_ticks': 100, 'actual_compute_capability': [12, 0]}
        memory = {'cgroup': '/sys/fs/cgroup/user.slice/owned', 'max_bytes': 8 * 2**30, 'current_bytes': 1, 'peak_bytes': 2}
        timing = {key: 1. for key in ('forward_wall_seconds', 'backward_wall_seconds', 'forward_CUDA_event_ms', 'backward_CUDA_event_ms')}
        timing.update(peak_allocated_bytes=1, peak_reserved_bytes=2)
        check = {label: {'exact_equal': True, 'raw_bytes_exact': True} for label in helper.LABELS}
        runs = {phase: {'timing': timing, 'actual_owned_memory': memory} for phase in helper.ORDER}
        runs['candidate']['readout'] = {'mode': 'kv_block_accumulation', 'kv_flushes': 8, 'kv_flush_bytes': 100, 'accumulator_bytes': 10}
        profile = {'checks_against_baseline_after': copy.deepcopy(check), 'strict_bytes_pass': True,
            'original_baseline_replays': 1, 'timing_excluded_from_BCB': True, 'input_sha256': {'Q': 'q'},
            'whole_model_or_policy_qualified': False, 'full_cycle_speed_qualified': False,
            'artifact_bytes_at_profile_export': 100, **{key: memory for key in (
                'actual_owned_memory_before', 'actual_owned_memory_after_replay', 'actual_owned_memory_after_export')}}
        report = {**started, 'runs': runs, 'checks': {'candidate': copy.deepcopy(check), 'baseline_after': copy.deepcopy(check)},
            'untimed_original_profile': profile, 'KV_transfer_model': {'candidate_expected_KV_D2H_bytes': 100, 'largest_accumulator_bytes': 10},
            'strict_component_pass': True, 'status': 'strict_component_pass', 'input_sha256': {'Q': 'q'},
            'actual_owned_memory': memory, 'actual_peak_including_result_inspection_bytes': 2,
            'whole_model_or_policy_qualified': False, 'end_to_end_50_percent_less_elapsed_verified': False}
        return started, report, manifest, owner

    def test_classification_profile_bytes_and_runtime_failure(self):
        started, report, manifest, owner = self._rows()
        classify = lambda properties: helper.classify('profile', properties, started, report, manifest, owner, 'exact')
        success = {'Result': 'success', 'ExecMainStatus': '0'}
        self.assertTrue(classify(success)['strict_component_qualified'])
        report['untimed_original_profile']['checks_against_baseline_after']['dQ']['raw_bytes_exact'] = False
        with self.assertRaises(RuntimeError): classify(success)
        report['untimed_original_profile']['strict_bytes_pass'] = report['strict_component_pass'] = False
        report['status'] = 'strict_component_failed'
        self.assertEqual(classify(success)['classification'], 'strict_byte_failure')
        self.assertEqual(classify({'Result': 'exit-code', 'ExecMainStatus': '1'})['classification'], 'runtime_failure')
        owner['invocation_id'] = 'b' * 32
        with self.assertRaises(RuntimeError): classify({'Result': 'exit-code', 'ExecMainStatus': '1'})

    def test_exact_lease_guard_preserved(self):
        owner = {'unit': 'owned.service', 'main_pid': 42}
        row = {'id': helper.IDENT, 'unit': owner['unit'], 'main_pid_at_launch': '42', 'state_at_launch': 'active'}
        state = {'leases': [copy.deepcopy(row)], 'active_lab_jobs': [copy.deepcopy(row)]}
        helper.end_exact_lease(state, helper.IDENT, owner, {'path': 'proof', 'sha256': 'hash'}, 'now')
        self.assertEqual(state['leases'][0]['state_at_launch'], 'ended'); self.assertEqual(state['active_lab_jobs'], [])
        with self.assertRaises(RuntimeError): helper.end_exact_lease(state, helper.IDENT, owner, {'path': 'proof', 'sha256': 'hash'}, 'now')

    def test_tiny_saved_artifact_hashes_caps_and_cuda_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory); runs = {}
            for phase in helper.ORDER:
                path = out / (phase + '.safetensors'); path.write_bytes(b'tiny-fixture')
                runs[phase] = {'raw_tensors': helper.link(path)}
            trace = out / 'original_V8_untimed_trace.json'; trace.write_text('{"traceEvents": [{"cat": "kernel"}]}')
            summary = out / 'original_V8_untimed_operator_summary.json'
            metadata = {'kind': 'original_V8_8767_untimed_operator_summary_v1', 'activities': ['CPU', 'CUDA'],
                'record_shapes': False, 'tensor_input_shapes_captured': False, 'timing_excluded_from_BCB': True,
                'chrome_event_counts': {'kernel': 1}}
            summary.write_text(json.dumps(metadata))
            profile = {key: {**helper.link(path), 'bytes': path.stat().st_size}
                for key, path in (('trace', trace), ('operator_summary', summary))}
            report = {'runs': runs, 'untimed_original_profile': profile}
            self.assertEqual(len(helper.completed_links(out, report)), 3)
            with patch.object(helper, 'TRACE_CAP', 1), self.assertRaises(RuntimeError): helper.completed_links(out, report)
            (out / 'baseline_after.safetensors').write_bytes(b'changed-tiny-fixture')
            with self.assertRaises(RuntimeError): helper.completed_links(out, report)


if __name__ == '__main__': unittest.main()
