import json
import unittest

from benchmarks.training_perf.inference_adk_provider_occupancy import occupancy, timestamps


class ProviderOccupancyTests(unittest.TestCase):
    def test_crossing_intervals_conserve_clipped_area(self):
        result = occupancy([(-10, 5), (3, 20), (30, 40)], 0, 10)
        self.assertEqual(result['mean_outstanding'], 1.2)
        self.assertEqual(result['maximum_outstanding'], 2)
        self.assertEqual(result['empty_wall_fraction'], 0)

    def test_simultaneous_end_start_and_zero_length_do_not_spike(self):
        result = occupancy([(0, 5), (5, 10), (5, 5)], 0, 10)
        self.assertEqual(result['maximum_outstanding'], 1)
        self.assertEqual(result['mean_outstanding'], 1)

    def test_empty_gaps_and_invalid_order(self):
        self.assertEqual(occupancy([(2, 4), (6, 8)], 0, 10)['empty_wall_fraction'], .6)
        self.assertEqual(occupancy([], 0, 10)['empty_wall_fraction'], 1)
        with self.assertRaises(AssertionError):
            occupancy([(5, 3)], 0, 10)

    def test_duplicate_events_keep_only_timing_fields(self):
        rows = [dict(type='start', call_id=1, client_started_ns=2, model_started_ns=3,
                     parameters=dict(private_payload='excluded')),
                dict(type='finish', call_id=1, finished_ns=8, usage=dict(private_payload='excluded'))]
        data = b'\n'.join(json.dumps(row).encode() for row in rows + rows)
        self.assertEqual(timestamps(data), {1: dict(start=(2, 3), terminal=(8, 'finish'))})

    def test_inconsistent_terminal_is_rejected(self):
        data = b'\n'.join(json.dumps(dict(type='finish', call_id=1, finished_ns=value)).encode()
                          for value in [4, 5])
        with self.assertRaises(AssertionError):
            timestamps(data)


if __name__ == '__main__':
    unittest.main()
