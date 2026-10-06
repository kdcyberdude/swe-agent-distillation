"""Three CPU proxy boundary checks; no GPU-shaped storage is allocated."""
import ast
from contextlib import contextmanager
import copy
import inspect
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters')]
import torch
import persistent_MLP_input_vjp_megakernel_v1 as old
import persistent_MLP_input_vjp_megakernel_v2 as c
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


class CUDAProxy:
    def __init__(self): self.current = 0; self.calls = []
    @contextmanager
    def device(self, device):
        before = self.current; self.current = device.index; self.calls.append(('enter', self.current))
        try: yield
        finally: self.current = before; self.calls.append(('restore', before))
    def get_device_capability(self, device):
        return (12, 0)
    def get_device_properties(self, device):
        return SimpleNamespace(multi_processor_count=4, shared_memory_per_block_optin=99 * 1024)


class CUDAShapedHeader:
    """Tensor-free header proxy, never a CUDA allocation or capacity proof."""
    def __init__(self, shape):
        self.shape, self.device = shape, torch.device('cuda', 5)
        self.dtype, self.ndim, self.requires_grad = torch.bfloat16, 2, False
    def is_contiguous(self): return True


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())
    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def run_proxy(self, fail=False, shared=0, use_old=False):
        cuda = CUDAProxy(); events = []
        self.last_cuda, self.last_events = cuda, events
        class Kernel:
            def warmup(self, *args, **kwargs):
                if cuda.current != 5: raise RuntimeError('Original wrong-current-device boundary reproduced')
                events.append(('warmup', cuda.current)); return SimpleNamespace(metadata=SimpleNamespace(shared=shared))
            def __getitem__(self, grid):
                def launch(*args, **kwargs):
                    events.append(('launch', cuda.current))
                    if fail: raise RuntimeError('Injected launch-boundary failure')
                return launch
        header = CUDAShapedHeader((1, 21504)); weight = CUDAShapedHeader((21504, 5376))
        def readback():
            if cuda.current != 5: raise RuntimeError('Readback must stay in operand-device scope')
            events.append(('readback', cuda.current)); return SimpleNamespace(tolist=lambda: [256, 0, 84])
        control = SimpleNamespace(cpu=readback)
        fake = SimpleNamespace(bfloat16=torch.bfloat16, int32=torch.int32, cuda=cuda,
            backends=SimpleNamespace(cuda=SimpleNamespace(matmul=SimpleNamespace(allow_bf16_reduced_precision_reduction=False))),
            empty=lambda *args, **kwargs: object(), zeros=lambda count, **kwargs: control if count == 3 else object())
        function, scope = (old.input_vjp_pair, old.__dict__) if use_old else (c.input_vjp_pair, c._scope)
        with patch.dict(sys.modules, torch=fake), patch.dict(scope, _persistent_pair=Kernel()):
            result = function(header, header, weight, weight, enabled=True)
        return cuda, events, result

    def test_device_scope_contains_compile_launch_readback_and_restores(self):
        with self.assertRaisesRegex(RuntimeError, 'wrong-current-device boundary reproduced'):
            self.run_proxy(use_old=True)
        cuda, events, result = self.run_proxy()
        self.assertEqual(events, [('warmup', 5), ('launch', 5), ('readback', 5)])
        self.assertEqual(cuda.calls, [('enter', 5), ('restore', 0)])
        self.assertEqual(cuda.current, 0); self.assertEqual(result[-1]['persistent_compute_launches'], 1)
        self.assertFalse(result[-1]['exact_CUBLAS_or_autograd_add_bytes_qualified'])

    def test_failed_launch_or_shared_cap_also_restore_and_refuse(self):
        for kwargs, cause in (({'fail': True}, 'launch-boundary failure'), ({'shared': 100 * 1024}, 'shared memory')):
            with self.assertRaisesRegex((RuntimeError, ValueError), cause): self.run_proxy(**kwargs)
            self.assertEqual(self.last_cuda.current, 0)
            self.assertEqual(self.last_cuda.calls[-1], ('restore', 0))

    def test_only_one_scope_added_original_kernel_and_CPU_default_unchanged(self):
        tree = copy.deepcopy(c._tree); function = tree.body[0]
        node = function.body[c._index]
        self.assertIsInstance(node, ast.With)
        self.assertEqual(ast.unparse(node.items[0].context_expr), 'torch.cuda.device(device)')
        function.body[c._index:] = node.body
        self.assertEqual(ast.dump(tree, include_attributes=False),
            ast.dump(ast.parse(inspect.getsource(old.input_vjp_pair)), include_attributes=False))
        self.assertIs(c._persistent_pair, old._persistent_pair)
        gradient = torch.ones((1, 2), dtype=torch.bfloat16); weight = torch.ones((2, 1), dtype=torch.bfloat16)
        with full_precision_bf16_reduction(), patch.object(torch.cuda, 'device', side_effect=AssertionError('No GPU scope for disabled/CPU')):
            self.assertEqual(c.input_vjp_pair(gradient, gradient, weight, weight)[-1]['mode'], 'original_torch')
            with self.assertRaisesRegex(ValueError, 'actual CUDA'): c.input_vjp_pair(gradient, gradient, weight, weight, enabled=True)


if __name__ == '__main__': unittest.main()
