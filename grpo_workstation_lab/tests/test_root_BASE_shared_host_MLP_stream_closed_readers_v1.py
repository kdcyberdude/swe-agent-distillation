"""Only new source substitutions, stream metadata and default-off boundaries."""
import ast
import contextlib
import copy
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'orchestration'))
import root_close_actual_BASE_shared_host_MLP_stream_cycle_v1 as close
import root_verify_actual_completed_BASE_shared_MLP_stream_cycle_v1 as reader


def require(ok, message):
    if not ok: raise ValueError(message)


class CPU(unittest.TestCase):
    def test_inverse_closure_retains_original_actions_and_failure_handling(self):
        actual = close.prepared_tree(); expected = close.original.prepared_tree()
        reverse = {'experiments/' + close.OUT.name: 'experiments/RESUMBASESHAREDMLP1',
            **dict(zip(close.OWNER, close.original.OWNER)), close.ARM: 'shared_host_dense_prepared_lazy_MLP',
            close.TERMINAL: 'root_actual_natural_terminal_before_original_update5_v1.json',
            'ROOT_actual_BASE_shared_host_MLP_stream_cycle_natural_terminal_v1': 'ROOT_actual_BASE_shared_host_MLP_cycle_natural_terminal_v1',
            'state.BASE_shared_host_MLP_stream_close_v1.tmp': 'state.BASE_shared_host_MLP_close_v1.tmp',
            'ROOT_actual_BASE_shared_host_MLP_stream_exact_lease_closed_v1': 'ROOT_actual_BASE_shared_host_MLP_exact_lease_closed_v1',
            'actual_shared_host_MLP_stream_owner_naturally_closed': 'actual_shared_host_MLP_owner_naturally_closed'}
        for node in ast.walk(actual):
            if isinstance(node, ast.Constant) and node.value in reverse: node.value = reverse[node.value]
        self.assertEqual(ast.dump(actual, include_attributes=False), ast.dump(expected, include_attributes=False))

    def test_inverse_verifier_retains_full144_raw_state_timing_and_memory_gates(self):
        actual = reader.prepared_tree(); expected = reader.mlp.prepared_tree()
        original_fixed = next(node.value for node in expected.body if isinstance(node, ast.Assign)
            and ast.unparse(node.targets[0]) == 'FIXED')
        imports = {reader.IMPORTS[key]: value for key, value in reader.mlp.IMPORTS.items()}
        values = {reader.REPLACEMENTS[key]: value for key, value in reader.mlp.REPLACEMENTS.items()}
        for node in ast.walk(actual):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in imports: alias.name = imports[alias.name]
            if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'FIXED': node.value = copy.deepcopy(original_fixed)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in values: node.value = values[node.value]
            if isinstance(node, ast.BinOp) and ast.unparse(node) == "G / 'reports/" + close.INPUTS.name + "'":
                node.right = ast.Constant('reports/' + reader.mlp.OBSERVATION.name)
        verify = next(node for node in actual.body if isinstance(node, ast.FunctionDef) and node.name == 'verify')
        verify.body = [node for node in verify.body if ast.unparse(node) not in (
            "require_four_streams(rows['update'], require)", 'remember(MLP_SOURCE, pins)')]
        self.assertEqual(verify.body[-1].value.keys.pop().value, 'actual_four_stable_stream_profiles')
        verify.body[-1].value.values.pop()
        self.assertEqual(ast.dump(actual, include_attributes=False), ast.dump(expected, include_attributes=False))

    def test_defaults_never_read_actual_evidence_or_execute_original_core(self):
        allowed = {Path(close.original.__file__), close.original.CORE, reader.MLP_SOURCE, reader.mlp.CORE}
        real = Path.read_bytes
        def source_only(path):
            self.assertIn(path, allowed); return real(path)
        with patch.object(Path, 'read_bytes', source_only), patch('builtins.exec', side_effect=AssertionError('no execution')), \
                contextlib.redirect_stdout(io.StringIO()):
            for module in (close, reader):
                row = module.main([]); self.assertEqual(row['runtime_actions'], 0); self.assertFalse(row['qualification_claimed'])
        with patch.object(Path, 'read_bytes', side_effect=AssertionError('no unbound evidence read')):
            with self.assertRaises(RuntimeError): reader.execute(None, reader.OUTPUT)

    def test_actual_four_stream_release_usage_and_counter_refusals(self):
        stats = {'closed': True, 'state_cleared': True, 'all_streams_fenced': True,
            'fenced_streams': [True]*4, 'stream_handles': [11, 12, 13, 14], 'eligible_forwards': 120,
            'eligible_backwards': 60, 'inner_calls': 720, 'drained_calls': 720,
            'max_pending_calls': 4, 'fallback_forwards': 0, 'fallback_lengths': {}}
        backward = {'actual_four_stream_scope': {'enabled': True, 'all61_original_configs_restored': True,
            'scope_statistics': stats}, 'stream_scope_closed_before_gradient_inspection': True,
            'stream_scope_closed_before_step': True, 'attention_execution_profile': reader.BACKEND}
        rows = {str(rank): {'backward': copy.deepcopy(backward)} for rank in range(6)}
        reader.require_four_streams(rows, require)
        for key, value in (('fenced_streams', [True]*3+[False]), ('stream_handles', [11]*4),
                ('closed', False), ('state_cleared', False), ('all_streams_fenced', False),
                ('drained_calls', 719), ('eligible_backwards', 0), ('max_pending_calls', 5),
                ('max_pending_calls', True), ('fallback_forwards', 1), ('fallback_lengths', {'32768': 1})):
            bad = copy.deepcopy(rows); bad['0']['backward']['actual_four_stream_scope']['scope_statistics'][key] = value
            with self.assertRaises(ValueError): reader.require_four_streams(bad, require)
        for key in ('stream_scope_closed_before_gradient_inspection', 'stream_scope_closed_before_step'):
            bad = copy.deepcopy(rows); bad['0']['backward'][key] = False
            with self.assertRaises(ValueError): reader.require_four_streams(bad, require)
        bad = copy.deepcopy(rows); bad['0']['backward']['actual_four_stream_scope']['all61_original_configs_restored'] = False
        with self.assertRaises(ValueError): reader.require_four_streams(bad, require)


if __name__ == '__main__': unittest.main()
