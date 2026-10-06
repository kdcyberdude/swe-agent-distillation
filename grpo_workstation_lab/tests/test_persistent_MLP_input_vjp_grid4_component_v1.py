"""Five CPU checks for only grid4 and fresh owner wiring; no CUDA storage."""
import ast
import copy
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import torch
import persistent_MLP_input_vjp_megakernel_v4 as b
import persistent_MLP_input_vjp_grid4_component_v1 as c
import launch_persistent_MLP_input_vjp_grid4_component_parent_v1 as p
import test_persistent_MLP_input_vjp_component_v1 as original
from test_persistent_MLP_input_vjp_megakernel_v2 import CUDAProxy, CUDAShapedHeader


class CPU(original.CPU):
    # Reuse only the changed metadata/owner/API/dry boundaries; raw math unchanged.
    test_complete_raw_byte_gate_signed_zero_nonfinite_and_late_peak = None

    def test_only_grid_multiplier_changes_kernel_and_guards(self):
        tree = copy.deepcopy(b._tree)
        worker = next(node for node in ast.walk(tree) if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == 'workers' for target in node.targets))
        self.assertEqual(ast.unparse(worker.value), "min(4 * properties.multi_processor_count, layout['tiles'])")
        worker.value.args[0] = worker.value.args[0].right
        self.assertEqual(ast.dump(tree, include_attributes=False), ast.dump(b.previous._tree, include_attributes=False))
        self.assertIs(b._persistent_pair, b.previous._persistent_pair)
        self.assertIs(c.measured.__globals__['backend'], b)
        self.assertIs(c.run_component.__globals__['measured'], c.measured)
        for sms, rows in ((4, 1024), (170, 1), (170, 1024), (170, 575)):
            layout = b.task_layout(rows, 5376); workers = min(4 * sms, layout['tiles'])
            cuda = CUDAProxy(); events = []
            cuda.get_device_properties = lambda _: SimpleNamespace(multi_processor_count=sms, shared_memory_per_block_optin=99 * 1024)
            class Kernel:
                def warmup(self, *args, **kwargs):
                    events.append(('warmup', kwargs['grid'])); return SimpleNamespace(metadata=SimpleNamespace(shared=12288))
                def __getitem__(self, grid):
                    def launch(*args, **kwargs): events.append(('launch', grid))
                    return launch
            values = [layout['tasks'] + workers, 0, layout['tiles']]
            control = SimpleNamespace(cpu=lambda: SimpleNamespace(tolist=lambda: values))
            fake = SimpleNamespace(bfloat16=torch.bfloat16, int32=torch.int32, cuda=cuda,
                backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))),
                empty=lambda *args, **kwargs: object(), zeros=lambda count, **kwargs: control if count == 3 else object())
            g, w = CUDAShapedHeader((rows, 21504)), CUDAShapedHeader((21504, 5376))
            with patch.dict(sys.modules, torch=fake), patch.dict(b._scope, _persistent_pair=Kernel()):
                result = b.input_vjp_pair(g, g, w, w, enabled=True)
                self.assertEqual(result[-1]['workers'], workers)
                self.assertEqual(events, [('warmup', (workers,)), ('launch', (workers,))])
                self.assertEqual(cuda.current, 0)
                values[1] = 2
                with self.assertRaisesRegex(ValueError, 'dependency/finite/completion'): b.input_vjp_pair(g, g, w, w, enabled=True)
                self.assertEqual(cuda.current, 0)


for name in ('test_real_metadata_preflight_no_payload_and_wrong_scope_refusals',
        'test_actual_owner_header_refuses_before_component_CUDA_query',
        'test_effective_measured_API_timing_profile_and_original_CPU_math',
        'test_parent_actual_dry_build_typed_review_and_effective_bindings'):
    old = getattr(original.CPU, name)
    constants = tuple(value.replace('persistent_MLP_input_vjp_component_v1', 'persistent_MLP_input_vjp_grid4_component_v1')
        if isinstance(value, str) else 29816 if value == 29812 else value for value in old.__code__.co_consts)
    setattr(CPU, name, FunctionType(old.__code__.replace(co_consts=constants), {**old.__globals__, 'c': c, 'p': p},
        argdefs=old.__defaults__))

if __name__ == '__main__': unittest.main()
