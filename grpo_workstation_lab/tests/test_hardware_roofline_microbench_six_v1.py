import ast
import builtins
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).parents[1] / 'adapters'))
import hardware_roofline_microbench_six_v1 as bench


class SixCPUChecks(unittest.TestCase):
    def test_inverse_only_original_timing_helper_changed(self):
        restored = copy.deepcopy(bench._measure_tree)
        original_timed = next(x for x in ast.walk(bench._original_measure)
            if isinstance(x, ast.FunctionDef) and x.name == 'timed')
        changed = next(x for x in ast.walk(restored)
            if isinstance(x, ast.FunctionDef) and x.name == 'timed')
        changed.body = copy.deepcopy(original_timed.body)
        self.assertEqual(ast.dump(restored), ast.dump(bench._original_measure))
        self.assertIs(bench._scope['measure'].__globals__['synchronized_timed'], bench.synchronized_timed)

    def test_default_no_Torch_or_process_launch(self):
        ordinary = builtins.__import__
        def blocked(name, *args, **kwargs):
            if name == 'torch' or name.startswith('torch.'):
                raise AssertionError('Default attempted Torch import')
            return ordinary(name, *args, **kwargs)
        with patch('builtins.__import__', blocked), patch.object(bench.subprocess, 'run',
                side_effect=AssertionError('Default attempted child launch')), patch('builtins.print'):
            result = bench.main([])
        self.assertEqual(result['fixed_world_size'], 6)
        self.assertEqual(result['aggregate_maximum_pinned_host_bytes'], 3 * 1024 ** 3)
        self.assertFalse(result['execute'])

    def test_mocked_CPU_barrier_delay_excluded_from_both_timers(self):
        clock, barriers = [0.0], []
        def barrier():
            barriers.append(clock[0])
            clock[0] += 100
        def call():
            clock[0] += .05
        class Event:
            def record(self):
                pass
            def synchronize(self):
                clock[0] += 1
            def elapsed_time(self, end):
                return 50
        torch = SimpleNamespace(distributed=SimpleNamespace(barrier=barrier),
            cuda=SimpleNamespace(Event=lambda **kw: Event(), synchronize=lambda: None))
        with patch.object(bench.time, 'perf_counter', side_effect=lambda: clock[0]), \
                patch.object(bench, 'stamp', side_effect=lambda: {'monotonic_ns': int(clock[0] * 1e9)}):
            result = bench.synchronized_timed(torch, 'copy', call, 1024, 'bytes')
        self.assertEqual(len(barriers), 22)
        for duration in result['host_completion_seconds']:
            self.assertAlmostEqual(duration, 1.05)
        self.assertEqual(result['CUDA_event_seconds'], [.05] * 10)
        self.assertEqual(len(result['trials']), 10)

    def test_aggregate_counts_six_payloads_and_common_interval_skew(self):
        rows = []
        for rank in range(6):
            trial = {'start': {'monotonic_ns': 1_000_000_000 + rank * 1000},
                'end': {'monotonic_ns': 1_200_000_000 + rank * 1000}}
            rows.append({'physical_index': rank, 'results': [{'phase': 'pinned_H2D',
                'work_per_call': 512, 'work_unit': 'payload_bytes', 'trials': [trial] * 10}]})
        result = bench.aggregate(rows)[0]
        self.assertAlmostEqual(result['median_all_six_work_per_second'], 6 * 512 / .200005)
        rows[-1]['physical_index'] = 0
        with self.assertRaises(ValueError):
            bench.aggregate(rows)


if __name__ == '__main__':
    unittest.main()
