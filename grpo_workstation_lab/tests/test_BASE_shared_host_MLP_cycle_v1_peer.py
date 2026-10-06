"""Actual imported update-body lifecycle with tiny CPU sentinels, no artifacts."""
from contextlib import contextmanager
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / 'adapters'),
    str(Path(__file__).resolve().parents[1] / 'orchestration')]
import torch
import torch.distributed as dist
import BASE_shared_host_MLP_cycle_worker_v1 as w


class SoleStepStop(RuntimeError):
    pass


class PeerLifecycle(unittest.TestCase):
    def setUp(self):
        self.assertEqual(os.environ['CUDA_VISIBLE_DEVICES'], '')
        self.assertFalse(torch.cuda.is_initialized())

    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())
        self.assertIsNone(w._SCOPE)
        self.assertIsNone(w.mlp_caller._ACTIVE)
        self.assertIs(w.mlp_caller.norm.clear_native_marlin_gpu_cache, w.mlp_caller._NORM_CLEAR)

    def run_fixture(self, failure):
        caller = w.mlp_caller
        with patch.object(caller.original, 'setup_shared_host_backing', return_value=SimpleNamespace()):
            storage = caller.setup_shared_host_mlp_cache(lambda *a: None, lambda *a: None, object(), 'a' * 64)
        observer = caller.comparison.PreparedObserver(lambda *_: ())
        weight = torch.ones((2, 2), dtype=torch.bfloat16)
        stem = 'model.language_model.layers.5.mlp.gate_proj'
        spec = {'stem': stem, 'layer': 5, 'shape': (2, 2), 'path': 'CPU_ONLY',
            'checkpoint_stat': (0, 0, 0, 0), 'group_stems': (stem,),
            'group_shape': (2, 2), 'output_slice': (0, 2)}
        events = []

        @contextmanager
        def factory_scope(_):
            w._SCOPE = {'MLP': storage, 'observer': observer}
            try:
                with caller.factory_scope(storage):
                    yield
            finally:
                w._SCOPE = None

        def backward(*args, **kwargs):
            self.assertIs(caller._ACTIVE, storage)
            storage.cache.stage(weight, spec, torch.device('cpu'))
            events.append('backward')
            if failure == 'backward':
                raise RuntimeError('CPU_BACKWARD_FAILURE')
            return {'training_macro_rounds': 24, 'real_call_forwards': 24,
                'complete_group_backward': True, 'original_native_objective_loss_exact': True, 'grad_norm': 3.}

        def compare(*args, **kwargs):
            self.assertTrue(storage.cache.empty())
            self.assertIsNone(caller._ACTIVE)
            events.append('compare')
            if failure == 'comparison':
                raise RuntimeError('CPU_COMPARISON_FAILURE')
            return {'CPU_SENTINEL_ONLY': True}

        actual_clear = caller.clear_before_step

        def clear(actual):
            actual_clear(actual)
            events.append('clear')

        def step(*args):
            self.assertTrue(storage.cache.empty())
            self.assertIsNone(caller._ACTIVE)
            self.assertIs(caller.norm.clear_native_marlin_gpu_cache, caller._NORM_CLEAR)
            self.assertLess(events.index('compare'), len(events) - 1)
            self.assertEqual(events[-1], 'clear')
            events.append('step')
            raise SoleStepStop('CPU_NO_OPTIMIZER_STEP_EXECUTED')

        with TemporaryDirectory(prefix='MLP_peer_lifecycle_') as root:
            artifact = Path(root); (artifact / w.ARM / 'update').mkdir(parents=True)
            patches = {'owned_start': lambda *_: ({'source_sha256': {}}, {}, {}, artifact, 0, {}),
                'evidence': lambda *_: {}, 'atomic_new_json': lambda *_: None,
                'immutable_inputs': lambda *_: {'CPU_SENTINEL': 'unchanged'},
                'shared_factory_scope': factory_scope,
                'load_initial_BASE': lambda *_: (object(), SimpleNamespace(state_dict=lambda: {}), torch.device('cpu'), 'EMPTY'),
                'initial_state': lambda *_: {'CPU_CUDA_RNG': 'RNG'},
                'run_backward': lambda *_: w._cached_branch(),
                'require_cache_closed': lambda *_: {}, 'state_summary': lambda *_: 'EMPTY',
                'rng_summary': lambda *_: 'RNG', 'save_gradients': lambda *_: {},
                'compare_before_step': compare, 'clip_and_step': step}
            with patch.dict(vars(w), patches), \
                    patch.object(w._original_shared_backward, 'run_branch', side_effect=backward), \
                    patch.object(caller, 'clear_before_step', side_effect=clear), \
                    patch.object(w.learner.old, 'frozen_base_fingerprints', return_value='UNCHANGED'), \
                    patch.object(torch.cuda, 'reset_peak_memory_stats'), patch.object(torch.cuda, 'synchronize'), \
                    patch.object(dist, 'barrier'), patch.object(dist, 'destroy_process_group') as destroy:
                expected = 'CPU_NO_OPTIMIZER_STEP_EXECUTED' if failure is None else 'CPU_' + failure.upper() + '_FAILURE'
                with self.assertRaisesRegex(RuntimeError, expected):
                    w._update(artifact / 'manifest.json', w.ARM)
                destroy.assert_called_once()
        self.assertTrue(storage.cache.empty())
        self.assertIsNone(observer.profile)
        return events

    def test_exact_update_comparison_clear_soleStep_order(self):
        events = self.run_fixture(None)
        self.assertEqual(events.count('step'), 1)
        self.assertEqual(events.count('compare'), 1)

    def test_backward_and_comparison_refuse_step_and_cleanup(self):
        for failure in ('backward', 'comparison'):
            with self.subTest(failure=failure):
                self.assertNotIn('step', self.run_fixture(failure))


if __name__ == '__main__':
    unittest.main()
