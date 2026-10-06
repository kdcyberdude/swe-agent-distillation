"""Minimal CPU-only inverse/actual-verifier checks of the additive identity repair."""
import ast
import builtins
from contextlib import redirect_stdout
import ctypes
import ctypes.util
import importlib
import io
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

ADAPTERS = Path(__file__).resolve().parents[1] / 'adapters'
sys.path.insert(0, str(ADAPTERS))
import V8_eight_stream_fixed_six_calibration_v2 as v2
import test_V8_eight_stream_fixed_six_calibration_v1 as old_tests


class Checks(unittest.TestCase):
    def test_inverse_AST_leaves_every_math_and_lifetime_statement_unchanged(self):
        tree = v2.worker_tree()
        class Restore(ast.NodeTransformer):
            def visit_Assign(self, node):
                if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'actual_identity':
                    return next(value for value in ast.walk(ast.parse(v2.inspect.getsource(v2.original.worker)))
                        if isinstance(value, ast.Expr) and ast.unparse(value).startswith('require(str(props.uuid)'))
                return self.generic_visit(node)
        tree = Restore().visit(tree)
        for node in ast.walk(tree):
            if isinstance(node, ast.Dict):
                positions = [i for i, key in enumerate(node.keys) if isinstance(key, ast.Constant)
                    and key.value in ('pci_bus_id', 'torch_properties_uuid')]
                for index in reversed(positions):
                    del node.keys[index], node.values[index]
                for index, key in enumerate(node.keys):
                    if isinstance(key, ast.Constant) and key.value == 'GPU_uuid':
                        node.values[index] = ast.parse('str(props.uuid)', mode='eval').body
            elif isinstance(node, ast.Constant) and node.value == 'V8_eight_stream_fixed_six_rank_result_v2':
                node.value = 'V8_eight_stream_fixed_six_rank_result_v1'
        self.assertEqual(ast.dump(tree, include_attributes=False),
            ast.dump(ast.parse(v2.inspect.getsource(v2.original.worker)), include_attributes=False))
        self.assertIs(v2.CONTRACT, v2.original.CONTRACT)
        self.assertIs(v2.RESOURCE, v2.original.RESOURCE)

    def test_actual_original_CUDA_ordinal_zero_to_bus_NVML_all_physical_ranks(self):
        tree = ast.parse((ADAPTERS / 'qat_load_probe.py').read_text())
        nodes = [node for node in tree.body if isinstance(node, ast.FunctionDef)
            and node.name in ('canonical_pci_bus_id', 'assert_rank_gpu_identity', 'verify_rank_gpu')]
        expected_node = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'EXPECTED_GPUS' for target in node.targets))
        identities = ModuleType('qat_load_probe')
        identities.__dict__.update(ctypes=ctypes, EXPECTED_GPUS=ast.literal_eval(expected_node.value))
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(ADAPTERS / 'qat_load_probe.py'), 'exec'), identities.__dict__)
        class GetBus:
            calls = []
            bus = None
            def __call__(self, buffer, length, ordinal):
                self.calls.append(ordinal)
                buffer.value = self.bus.encode()
                return 0
        get_bus = GetBus()
        runtime = SimpleNamespace(cudaDeviceGetPCIBusId=get_bus)
        nvml = ModuleType('pynvml')
        nvml.nvmlInit = lambda: None
        nvml.nvmlShutdown = lambda: None
        nvml.nvmlDeviceGetHandleByPciBusId = lambda bus: bus
        actual_uuid = ['']
        nvml.nvmlDeviceGetUUID = lambda handle: actual_uuid[0].encode()
        with patch.dict(sys.modules, {'qat_load_probe': identities, 'pynvml': nvml}), \
                patch.object(ctypes, 'CDLL', return_value=runtime), patch.object(ctypes.util, 'find_library', return_value=None):
            for rank in range(6):
                get_bus.bus, actual_uuid[0] = identities.EXPECTED_GPUS[rank]
                props = SimpleNamespace(name='NVIDIA GeForce RTX 5090' if rank in (0, 1, 5)
                    else 'NVIDIA GeForce RTX 4090', uuid='deliberately-non-authoritative-format')
                result = v2.verify_physical_rank(rank, props)
                self.assertEqual(result['uuid'], v2.UUIDS[rank])
                self.assertEqual(result['pci_bus_id'], get_bus.bus)
                self.assertEqual(result['torch_properties_uuid'], props.uuid)
            actual_uuid[0] = v2.UUIDS[0]
            with self.assertRaisesRegex(RuntimeError, 'resolved to'):
                v2.verify_physical_rank(5, props)
        self.assertEqual(get_bus.calls, [0] * 7)

    def test_effective_globals_default_and_child_protocol_reuse(self):
        for function in (v2.worker, v2.main, v2.execution_gate, v2.child_command, v2.wait_for_owner,
                v2.verify_physical_rank):
            missing = old_tests.global_loads(function.__code__) - function.__globals__.keys() - vars(builtins).keys()
            self.assertEqual(missing, set(), function.__name__)
        self.assertIs(v2.worker.__globals__, vars(v2))
        self.assertIs(v2.main.__globals__, vars(v2))
        with patch.object(old_tests, 'worker', v2):
            for name in ('test_default_and_child_entry_are_fixed_and_import_safe',
                    'test_real_pre_torch_gate_refuses_missing_lease_before_any_reads',
                    'test_owner_publication_wait_blocks_gate_and_timeout_refuses'):
                old_tests.Checks(name).debug()
        with patch('builtins.__import__', old_tests.no_torch), redirect_stdout(io.StringIO()):
            result = v2.main([])
        self.assertEqual(result['id'], 'V8EIGHTSTREAMSIX8767V2')
        self.assertEqual(result['kind'], 'V8_eight_stream_fixed_six_CPU_plan_v2')


if __name__ == '__main__':
    unittest.main()
