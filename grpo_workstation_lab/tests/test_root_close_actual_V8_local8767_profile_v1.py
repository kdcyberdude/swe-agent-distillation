"""Focused no-runtime local closure binding, inverse AST and saved-shape guards."""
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
import root_close_actual_V8_local8767_profile_v1 as helper
import test_root_close_actual_V8_global8767_profile_v1 as oldtests


class LocalClosureChecks(unittest.TestCase):
    def test_default_read_free_and_exact_owner_binding(self):
        with (patch.object(sys, 'argv', ['closure']), patch.object(helper, 'load', side_effect=AssertionError('read')),
                patch.object(helper, 'close', side_effect=AssertionError('runtime')), patch('sys.stdout', new_callable=io.StringIO) as output):
            helper.main()
        dry = json.loads(output.getvalue())
        self.assertEqual(dry['id'], 'V8LOCAL8767PROFILE5090V1')
        self.assertEqual(dry['service_actions'], 0)
        with patch.object(sys, 'argv', ['closure', '--execute']), self.assertRaises(RuntimeError): helper.main()
        with (patch.object(sys, 'argv', ['closure', '--execute', '--expected-main', '42', '--expected-start', '100',
                '--expected-invocation', 'a' * 32]), patch.object(helper, 'close') as close):
            helper.main()
        close.assert_called_once_with('profile')
        self.assertEqual(helper.EXPECTED_OWNER, (42, 100, 'a' * 32))
        helper.EXPECTED_OWNER = None

    def test_exact_inverse_and_effective_original_guards(self):
        reverse = {value: key for key, value in helper._LITERALS.items()}
        for name, forward in helper._FUNCTION_TREES.items():
            tree = copy.deepcopy(forward)
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in reverse:
                    node.value = reverse[node.value]
                elif isinstance(node, ast.Compare) and ast.unparse(node) == "readout['kv_flushes'] == 16":
                    node.comparators[0].value = 8
            self.assertEqual(ast.dump(tree), ast.dump(ast.parse(inspect.getsource(getattr(helper.original, name)))))
            self.assertIs(getattr(helper, name).__globals__, helper.__dict__)
        tree = copy.deepcopy(helper._tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                node.value = node.value.replace('ROOT_actual_V8_local8767_profile_component_',
                    'ROOT_actual_V8_global8767_profile_component_')
        self.assertEqual(ast.dump(tree), ast.dump(helper.original._tree))
        for name in ('bound', 'end_exact_lease', 'owned'):
            self.assertIs(helper.close.__globals__[name], getattr(helper.original, name))
        for name in ('immutable_inputs', 'classify', 'completed_links'):
            self.assertIs(helper.close.__globals__[name], getattr(helper, name))

    def test_local_flush_and_strict_failure_are_separate(self):
        started, report, manifest, owner = oldtests.ClosureChecks()._rows()
        report['runs']['candidate']['readout']['kv_flushes'] = 16
        success = {'Result': 'success', 'ExecMainStatus': '0'}
        classify = lambda: helper.classify('profile', success, started, report, manifest, owner, 'exact')
        self.assertTrue(classify()['strict_component_qualified'])
        report['runs']['candidate']['readout']['kv_flushes'] = 8
        with self.assertRaises(RuntimeError): classify()
        report['strict_component_pass'] = False; report['status'] = 'strict_component_failed'
        self.assertEqual(classify()['classification'], 'strict_byte_failure')
        self.assertFalse(classify()['strict_component_qualified'])

    def test_local_summary_kind_required(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory); runs = {}
            for phase in helper.ORDER:
                path = out / (phase + '.safetensors'); path.write_bytes(b'tiny-fixture')
                runs[phase] = {'raw_tensors': helper.link(path)}
            trace = out / 'original_V8_untimed_trace.json'; trace.write_text('{"traceEvents": []}')
            summary = out / 'original_V8_untimed_operator_summary.json'
            metadata = {'kind': 'original_V8_local_8767_untimed_operator_summary_v1', 'activities': ['CPU', 'CUDA'],
                'record_shapes': False, 'tensor_input_shapes_captured': False, 'timing_excluded_from_BCB': True,
                'chrome_event_counts': {'kernel': 1}}
            def report():
                summary.write_text(json.dumps(metadata))
                return {'runs': runs, 'untimed_original_profile': {
                    key: {**helper.link(path), 'bytes': path.stat().st_size}
                    for key, path in (('trace', trace), ('operator_summary', summary))}}
            self.assertEqual(len(helper.completed_links(out, report())), 3)
            metadata['kind'] = 'original_V8_8767_untimed_operator_summary_v1'
            with self.assertRaises(RuntimeError): helper.completed_links(out, report())


if __name__ == '__main__': unittest.main()
