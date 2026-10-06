import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import hardware_roofline_microbench_six_weighted_v1 as leaf
import launch_ROOT_hardware_calibration_six_weighted_v1 as parent


def rows():
    shape = (1024, 21504, 5376); work = 2 * shape[0] * shape[1] * shape[2]
    return [{'physical_index': rank, 'results': [{'phase': 'BF16_mm', 'M': shape[0], 'K': shape[1], 'N': shape[2],
        'work_per_call': work, 'actual_iterations': count, 'actual_operation_numerator': count * work,
        'measured_blocks': 1, 'trials': [{'start': {'monotonic_ns': rank * 100},
            'end': {'monotonic_ns': 2_000_000_000 + rank * 100}}]}]}
        for rank, count in enumerate(leaf.ITERATIONS[shape])]


class WeightedCPUChecks(unittest.TestCase):
    def test_fixed_counts_one_block_calls_and_no_iteration_collectives(self):
        calls, barriers = [], []
        class Event:
            def __init__(self, **kwargs): pass
            def record(self): pass
            def synchronize(self): pass
            def elapsed_time(self, other): return 1000
        torch = SimpleNamespace(distributed=SimpleNamespace(barrier=lambda: barriers.append(1)),
            cuda=SimpleNamespace(Event=Event, synchronize=lambda: None))
        shape = (1024, 21504, 5376); work = 2 * shape[0] * shape[1] * shape[2]
        result = leaf.weighted_timed(torch, 'BF16_mm', lambda: calls.append(1), work,
            'dense_FMA_equals_two_FLOPs', 5, shape)
        self.assertEqual(len(calls), 2303)
        self.assertEqual(len(barriers), 3)  # Original pre-warm barrier plus one measured pair.
        self.assertEqual(result['actual_iterations'], 2300)
        self.assertEqual(result['actual_operation_numerator'], 2300 * work)
        self.assertEqual(result['measured_blocks'], 1)
        with patch.object(leaf, '_copy_timed', return_value={'copy': 'unchanged'}) as original:
            self.assertEqual(leaf.weighted_timed(torch, 'pinned_H2D', None, 512, 'payload_bytes', 0, None), {'copy': 'unchanged'})
            original.assert_called_once_with(torch, 'pinned_H2D', None, 512, 'payload_bytes')

    def test_actual_sum_over_common_interval_and_refuses_wrong_quantity(self):
        inputs = rows(); result = leaf.aggregate(inputs)[0]
        expected = sum(row['results'][0]['actual_operation_numerator'] for row in inputs)
        self.assertEqual(result['actual_sum_FLOPs'], expected)
        self.assertEqual(result['common_covering_host_seconds'], 2.0000005)
        self.assertEqual(result['actual_sum_FLOPs_per_common_interval_second'], expected / 2.0000005)
        for field in ('actual_iterations', 'actual_operation_numerator'):
            bad = copy.deepcopy(inputs); bad[0]['results'][0][field] += 1
            with self.assertRaises(ValueError): leaf.aggregate(bad)

    def test_defaults_effective_measure_globals_dry_and_actual_child_protocol(self):
        self.assertEqual(leaf.main.__defaults__, (None,))
        self.assertEqual(leaf.worker.__defaults__, leaf.__dict__['__source'].worker.__defaults__)
        self.assertEqual(leaf.main.__globals__['__file__'], leaf.__file__)
        self.assertIs(leaf._scope['measure'].__globals__['weighted_timed'], leaf.weighted_timed)
        with patch('builtins.print'):
            dry = leaf.main([])
        self.assertEqual(dry['master_port'], 29846)
        self.assertEqual(dry['weighted_GEMM_iterations_by_physical_index'][0]['iterations'], [1600,1600,1000,1000,1000,1500])
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'result'
            def child(command, **kwargs):
                self.assertIn('--master-port=29846', command)
                self.assertIn(str(Path(leaf.__file__).resolve()), command)
                for rank, row in enumerate(rows()): (output / f'rank{rank}.json').write_text(json.dumps(row))
            with patch.object(leaf.subprocess, 'run', side_effect=child):
                actual = leaf.main(['--execute', '--output', str(output)])
            self.assertEqual(actual['kind'], 'hardware_roofline_microbench_six_weighted_complete_v1')
            self.assertEqual(json.loads((output / 'result.json').read_text()), actual)

    def test_parent_preserves_original_owner_execution_defaults_and_packet_gate(self):
        self.assertIs(parent.execute.__globals__, vars(parent))
        self.assertEqual(parent.execute.__defaults__, parent.__dict__['__source'].execute.__defaults__)
        self.assertIn('terminal_owned', parent.execute.__code__.co_names)
        self.assertIn('retire_exact_lease', parent.execute.__code__.co_names)
        with patch.object(sys, 'argv', [parent.__file__, '--execute']), patch.object(parent, 'build', side_effect=AssertionError('build')):
            with self.assertRaises(RuntimeError): parent.main()


if __name__ == '__main__': unittest.main()
