"""CPU-only checks of the new fixed-six protocol; no Torch/CUDA imports."""
import ast
import builtins
from contextlib import redirect_stdout
import dis
import importlib
import io
import json
from pathlib import Path
import sys
from types import CodeType, SimpleNamespace
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import V8_eight_stream_fixed_six_calibration_v1 as worker


def no_torch(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'safetensors', 'pynvml'):
        raise AssertionError('CPU fixture must not import runtime: ' + name)
    return original_import(name, *args, **kwargs)


original_import = builtins.__import__


def global_loads(code):
    names = {instruction.argval for instruction in dis.get_instructions(code)
        if instruction.opname == 'LOAD_GLOBAL'}
    for value in code.co_consts:
        if isinstance(value, CodeType):
            names |= global_loads(value)
    return names


class Checks(unittest.TestCase):
    def test_default_and_child_entry_are_fixed_and_import_safe(self):
        with patch('builtins.__import__', no_torch), redirect_stdout(io.StringIO()) as stream:
            result = worker.main([])
        self.assertTrue(result['CPU_dry_only'])
        self.assertFalse(result['runtime_admission'])
        self.assertEqual(json.loads(stream.getvalue())['contract'], worker.CONTRACT)
        output = worker.ROOT / 'grpo_workstation_lab/experiments' / worker.IDENT
        command = worker.child_command(output, output / 'parent_owned_v1.json', output / 'manifest.json')
        self.assertIn('--nproc-per-node=6', command)
        self.assertIn('--max-restarts=0', command)
        self.assertIn('--master-port=29840', command)
        self.assertEqual(command[8], str(Path(worker.__file__).resolve()))
        with patch.object(worker, 'worker', return_value='bound') as call, patch.object(worker, 'wait_for_owner') as wait:
            self.assertEqual(worker.main(['--execute', '--worker', '--output', str(output), '--owner',
                str(output / 'parent_owned_v1.json'), '--manifest', str(output / 'manifest.json')]), 'bound')
        call.assert_called_once()
        wait.assert_not_called()

    def test_every_effective_function_global_is_present_including_original_helpers(self):
        with patch('builtins.__import__', no_torch):
            helpers = importlib.import_module('kv_accumulator8767_BCB_component_v1')
        functions = [value for value in vars(worker).values() if callable(value)
            and hasattr(value, '__code__') and value.__module__ == worker.__name__]
        functions += [helpers.measured, helpers.previous.measured, helpers.previous.inputs,
            helpers.byte_compare, helpers.previous.strict_compare, helpers.shared.tensor_sha]
        for function in functions:
            missing = global_loads(function.__code__) - function.__globals__.keys() - vars(builtins).keys()
            self.assertEqual(missing, set(), function.__name__)
        self.assertIs(helpers.measured.__globals__, vars(helpers.control))
        self.assertIs(helpers.previous.measured.__globals__, vars(helpers.previous))

    def test_real_pre_torch_gate_refuses_missing_lease_before_any_reads(self):
        output = worker.ROOT / 'grpo_workstation_lab/experiments' / worker.IDENT
        with patch.dict(worker.os.environ, {}, clear=True), patch('builtins.__import__', no_torch), \
                patch.object(Path, 'read_text', side_effect=AssertionError('Gate must precede reads')):
            with self.assertRaisesRegex(ValueError, 'ROOT lease'):
                worker.execution_gate(output, output / 'parent_owned_v1.json', output / 'manifest.json', 0)

    def test_owner_publication_wait_blocks_gate_and_timeout_refuses(self):
        output = worker.ROOT / 'grpo_workstation_lab/experiments' / worker.IDENT
        owner = output / 'parent_owned_v1.json'
        with patch.object(Path, 'exists', side_effect=[False, True, True]), \
                patch.object(worker.time, 'monotonic', side_effect=[0, 0]), patch.object(worker.time, 'sleep') as sleep:
            worker.wait_for_owner(output, owner)
            sleep.assert_called_once_with(.05)
        with patch.object(Path, 'exists', return_value=False), \
                patch.object(worker.time, 'monotonic', side_effect=[0, 31]), patch.object(worker.time, 'sleep') as sleep:
            with self.assertRaisesRegex(ValueError, 'not published'):
                worker.wait_for_owner(output, owner)
            sleep.assert_not_called()
        with patch.object(worker, 'wait_for_owner', side_effect=ValueError('held')), \
                patch.object(worker, 'execution_gate') as gate:
            with self.assertRaisesRegex(ValueError, 'held'):
                worker.main(['--execute', '--output', str(output), '--owner', str(owner), '--manifest',
                    str(output / 'manifest.json')])
            gate.assert_not_called()

    def test_fixed_shapes_resource_and_raw_artifact_budget(self):
        self.assertEqual(worker.shapes(worker.CASES['global'])['dK'], [1, 4, 8767, 512])
        self.assertEqual(worker.shapes(worker.CASES['local'])['dK'], [1, 16, 8767, 256])
        self.assertEqual(worker.RESOURCE['per_gpu_peak_vram_gib_estimate_by_index'], [9] * 6)
        self.assertEqual(worker.CONTRACT['diagnostic_torch_reserved_bytes'], 8 * 2**30)
        self.assertEqual(worker.CONTRACT['old_capacity_gate_bytes'], 4 * 2**30)
        raw = 0
        for case in worker.CASES.values():
            for shape in worker.shapes(case).values():
                elements = 1
                for dimension in shape:
                    elements *= dimension
                raw += elements * 2 * 3 * 6
        self.assertEqual(raw, 19391201280)
        self.assertLess(raw + 24 * (worker.CONTRACT['trace_cap_bytes'] + worker.CONTRACT['summary_cap_bytes']), 24 * 2**30)

    def test_actual_stream_schema_rejects_incomplete_or_spoofed_scopes(self):
        readout = {'mode': 'eight_stable_streams_original_inner_calls', 'calls': 72, 'drained_calls': 72,
            'max_pending_calls': 8, 'original_CPU_add_order': True}
        scope = {'stream_handles': list(range(8)), 'inner_calls': 304, 'drained_calls': 304,
            'closed': True, 'state_cleared': True, 'all_streams_fenced': True, 'fenced_streams': [True] * 8}
        backend = SimpleNamespace(backward_readout=lambda: readout, scope_readout=lambda: scope)
        worker.check_streams(backend, 8, 72, closed=True)
        for key, value in (('stream_handles', [0] * 8), ('drained_calls', 303), ('all_streams_fenced', False)):
            saved = scope[key]
            scope[key] = value
            with self.assertRaises(ValueError):
                worker.check_streams(backend, 8, 72, closed=True)
            scope[key] = saved

    def test_untimed_storage_hook_observes_first_full_queue_deduplicates_and_restores(self):
        class Tensor:
            shape, device, dtype = (1, 2), 'cuda:0', 'bfloat16'
            def untyped_storage(self):
                return SimpleNamespace(data_ptr=lambda: 77, nbytes=lambda: 64)
            def stride(self):
                return (2, 1)
            def storage_offset(self):
                return 1
        filename = str(ADAPTERS / 'synthetic_fixture_only.py')
        namespace = {}
        exec(compile('def backward(pending):\n def drain():\n  return None\n drain()\n', filename, 'exec'), namespace)
        torch, backend = SimpleNamespace(Tensor=Tensor), SimpleNamespace(__file__=filename)
        prior = sys.getprofile()
        with worker.pending_storage_observer(torch, backend, 4) as snapshot:
            namespace['backward']([Tensor()] * 3)
            self.assertFalse(snapshot['observed'])
            namespace['backward']([Tensor()] * 4)
            self.assertTrue(snapshot['observed'])
            self.assertEqual(snapshot['pending_packets'], 4)
            self.assertEqual(len(snapshot['tensor_views']), 4)
            self.assertEqual(len(snapshot['distinct_storages']), 1)
            self.assertEqual(snapshot['distinct_observed_CUDA_storage_nbytes'], 64)
            json.dumps(snapshot)  # No retained Tensor/storage/frame objects.
        self.assertIs(sys.getprofile(), prior)
        with self.assertRaisesRegex(RuntimeError, 'fixture'):
            with worker.pending_storage_observer(torch, backend, 8):
                raise RuntimeError('fixture')
        self.assertIs(sys.getprofile(), prior)

    def test_profiles_do_not_add_trials_or_change_timed_arithmetic(self):
        tree = ast.parse(Path(worker.__file__).read_text())
        functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        profile = ast.unparse(functions['profile_replay'])
        self.assertIn('record_shapes=False', profile)
        self.assertIn('profile_memory=False', profile)
        self.assertIn('del discarded_timing', profile)
        self.assertEqual(sum(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and node.func.attr == 'measured' for node in ast.walk(functions['profile_replay'])), 1)
        timed = ast.unparse(functions['worker'])
        self.assertIn('helpers.measured(backend, case, values, dy, device)', timed)
        self.assertIn('helpers.byte_compare', timed)
        self.assertNotIn('FunctionType', timed)
        self.assertIn('four.stream_scope(device), eight.stream_scope(device)', timed)


if __name__ == '__main__':
    unittest.main()
