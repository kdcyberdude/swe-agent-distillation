"""Bounded CPU scheduling/method/admission checks; no CUDA or tensor payloads."""
import ast
import os
from pathlib import Path
import random
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters')]
import torch
from triton.runtime.jit import JITFunction
import persistent_MLP_input_vjp_megakernel_v1 as c
from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction


def scheduler(tasks, workers, seed):
    """Independent event simulation of asynchronous claims/producer completion."""
    randomizer = random.Random(seed)
    next_ticket, ready, done, active = 0, {}, [], [None] * workers
    for _ in range(10000):
        for rank in range(workers):
            if active[rank] is None and next_ticket < len(tasks):
                tile, kind = tasks[next_ticket]
                active[rank] = [tile, kind, randomizer.randint(1, 11) if kind < 2 else 0]
                next_ticket += 1
        progress = False
        for rank in randomizer.sample(range(workers), workers):
            task = active[rank]
            if task is None: continue
            tile, kind, remaining = task
            if kind < 2:
                task[2] -= 1; progress = True
                if remaining <= 1:
                    ready.setdefault(tile, set()).add(kind); active[rank] = None
            elif ready.get(tile) == {0, 1}:
                done.append(tile); active[rank] = None; progress = True
        if len(done) == len(tasks) // 3: return done
        if not progress: raise RuntimeError('Consumer blocks an unissued dependency')
    raise RuntimeError('Unbounded CPU scheduling simulation')


class CPU(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self): self.assertFalse(torch.cuda.is_initialized())

    def test_interleaved_dependencies_progress_under_adversarial_completion(self):
        tasks = [(tile, kind) for tile in range(17) for kind in range(3)]
        for workers in (1, 2, 3, 7, 31):
            for seed in range(10):
                self.assertEqual(sorted(scheduler(tasks, workers, seed)), list(range(17)))
        with self.assertRaisesRegex(RuntimeError, 'unissued dependency'):
            scheduler([(0, 2), (0, 0), (0, 1)], 1, 0)

    def test_actual_chunk_tails_workspace_and_masked_tile_coverage(self):
        for rows in (1, 537, 575, 1024):
            plan = c.task_layout(rows, 5376)
            self.assertEqual(plan['tasks'], plan['tiles'] * 3)
            self.assertEqual(plan['workspace_bytes'], rows * 5376 * 6 + plan['tiles'] * 4 + 12)
            self.assertLess(plan['estimated_staged_tiles_plus_accumulator_bytes'], c.MAX_SHARED_BYTES)
            ranges = [(start, min(start + c.BLOCK_M, rows)) for start in range(0, rows, c.BLOCK_M)]
            self.assertEqual([index for begin, end in ranges for index in range(begin, end)], list(range(rows)))
        for bad in (0, 1025, -1):
            with self.assertRaises(ValueError): c.task_layout(bad, 5376)

    def test_separate_BF16_GEMM_rounding_is_required_and_default_is_original(self):
        gradients = torch.ones((1, 2), dtype=torch.bfloat16)
        gate_weight = torch.tensor([[1.], [1 / 256]], dtype=torch.bfloat16)
        up_weight = torch.tensor([[-1.], [0.]], dtype=torch.bfloat16)
        with full_precision_bf16_reduction(), patch.object(torch.cuda, 'get_device_properties', side_effect=AssertionError('CPU default cannot query GPU')):
            gate, up, value, profile = c.input_vjp_pair(gradients, gradients, gate_weight, up_weight)
        self.assertEqual(gate.item(), 1.); self.assertEqual(up.item(), -1.)
        self.assertEqual(value.item(), 0.); self.assertEqual(profile['persistent_compute_launches'], 0)
        fused = (gradients.float().matmul(gate_weight.float()) + gradients.float().matmul(up_weight.float())).to(torch.bfloat16)
        self.assertNotEqual(value.item(), fused.item())

    def test_optional_GPU_frontdoor_refuses_CPU_wrong_bool_and_reduction(self):
        gradient = torch.ones((1, 2), dtype=torch.bfloat16); weight = torch.ones((2, 1), dtype=torch.bfloat16)
        with full_precision_bf16_reduction(), patch.object(torch.cuda, 'get_device_capability', side_effect=AssertionError('No CUDA query')):
            with self.assertRaisesRegex(ValueError, 'actual CUDA'):
                c.input_vjp_pair(gradient, gradient, weight, weight, enabled=True)
            with self.assertRaisesRegex(ValueError, 'bool opt-in'):
                c.input_vjp_pair(gradient, gradient, weight, weight, enabled='true')
        prior = torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        try:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
            with self.assertRaisesRegex(ValueError, 'reduction control'):
                c.input_vjp_pair(gradient, gradient, weight, weight)
        finally:
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = prior

    def test_real_JIT_source_has_persistent_tickets_tile_release_and_acquire(self):
        self.assertIsInstance(c._persistent_pair, JITFunction)
        tree = ast.parse(c._persistent_pair.src)
        source = ast.unparse(tree)
        self.assertIn('while task < total_tasks', source)
        self.assertIn('tile = task // 3', source); self.assertIn('kind = task % 3', source)
        self.assertIn("sem='release'", source); self.assertIn("sem='acquire'", source)
        self.assertIn('polls < POLL_LIMIT', source)
        self.assertIn('rounded = accumulator.to(tl.bfloat16)', source)
        self.assertNotIn('TensorDescriptor', source); self.assertNotIn('cuda.graph', source)
        self.assertFalse(c.ENABLED_BY_DEFAULT)


if __name__ == '__main__': unittest.main()
