import copy
import unittest

from baseline_32k import common600_memory_pct, sustained_mfu_status


class SustainedMeasurementTests(unittest.TestCase):
    def measurement(self):
        bounds = dict(MFU_lower_pct=15, MFU_upper_pct=16)
        return dict(native_runtime_complete=True, observer_capture_complete=True,
            common600=dict(start_ns=100, end_ns=600_000_000_100,
                observed_end_ns=600_000_000_100, actual_all6_ingress=True,
                ingress_waits_included=True),
            useful_FLOPs=dict(nominal_peak_TFLOPS=[209.5, 209.5, 165.2, 165.2, 165.2, 209.5],
                full_six_peak_TFLOPS=1124.1, whole=dict(bounds), windows=[
                dict(index=index, full_six=dict(bounds)) for index in range(10)]))

    def test_average_above_target_does_not_hide_failed_minute(self):
        measured = self.measurement()
        measured['useful_FLOPs']['windows'][3]['full_six'] = dict(MFU_lower_pct=8, MFU_upper_pct=9)
        result = sustained_mfu_status(measured, 10)
        self.assertEqual(result, dict(status='below_target', below_target_minutes=[4]))

    def test_lower_bound_must_meet_target_everywhere(self):
        measured = self.measurement()
        self.assertEqual(sustained_mfu_status(measured, 15)['status'], 'mfu_met')
        measured['useful_FLOPs']['windows'][0]['full_six']['MFU_lower_pct'] = 14.9
        self.assertEqual(sustained_mfu_status(measured, 15)['status'], 'unknown')

    def test_whole_interval_must_meet_target(self):
        measured = self.measurement()
        measured['useful_FLOPs']['whole'] = dict(MFU_lower_pct=8, MFU_upper_pct=9)
        self.assertEqual(sustained_mfu_status(measured, 10)['status'], 'below_target')

    def test_missing_duplicate_or_nonfinite_windows_stay_unknown(self):
        original = self.measurement()
        for change in ('missing', 'duplicate', 'nonfinite', 'inverted'):
            measured = copy.deepcopy(original)
            windows = measured['useful_FLOPs']['windows']
            if change == 'missing':
                windows.pop()
            elif change == 'duplicate':
                windows[-1]['index'] = 0
            elif change == 'nonfinite':
                windows[-1]['full_six']['MFU_lower_pct'] = float('nan')
            else:
                windows[-1]['full_six']['MFU_lower_pct'] = 17
            self.assertEqual(sustained_mfu_status(measured, 10)['status'], 'unknown', change)

    def test_interruption_or_missing_wait_time_stays_unknown(self):
        for key, value in [('observed_end_ns', None), ('observed_end_ns', 100),
                           ('observed_end_ns', float('nan')),
                           ('end_ns', 500_000_000_100), ('ingress_waits_included', False)]:
            measured = self.measurement()
            measured['common600'][key] = value
            self.assertEqual(sustained_mfu_status(measured, 10)['status'], 'unknown')
        self.assertEqual(sustained_mfu_status(None, 10)['status'], 'unknown')

    def test_missing_or_changed_compute_denominator_stays_unknown(self):
        for key, value in [('full_six_peak_TFLOPS', 209.5),
                           ('nominal_peak_TFLOPS', None),
                           ('nominal_peak_TFLOPS', [209.5]*6)]:
            measured = self.measurement()
            measured['useful_FLOPs'][key] = value
            self.assertEqual(sustained_mfu_status(measured, 10)['status'], 'unknown')

    def counters(self):
        return [dict(gpu=gpu, windows=[dict(index=index, seconds=60,
                    full_window_counter_coverage=True,
                    DRAM_PCIe_read_write_GB_s_lower=[100, 0, 0]) for index in range(10)]
                + [dict(index=None, seconds=600, full_window_counter_coverage=True,
                    DRAM_PCIe_read_write_GB_s_lower=[120, 0, 0])]) for gpu in range(6)]

    def test_memory_uses_whole_run_once_and_includes_boundary_samples(self):
        # Whole-run counters include samples straddling minute edges.
        self.assertAlmostEqual(common600_memory_pct(self.counters()), 100*6*120/8400)

    def test_memory_requires_all_distinct_devices_and_complete_whole_intervals(self):
        for change in ('missing_device', 'duplicate_device', 'missing_whole',
                       'duplicate_whole', 'uncovered', 'wrong_duration'):
            counters = self.counters()
            if change == 'missing_device':
                counters.pop()
            elif change == 'duplicate_device':
                counters[-1]['gpu'] = 0
            elif change == 'missing_whole':
                counters[-1]['windows'].pop()
            elif change == 'duplicate_whole':
                counters[-1]['windows'].append(dict(counters[-1]['windows'][-1]))
            elif change == 'uncovered':
                counters[-1]['windows'][-1]['full_window_counter_coverage'] = False
            else:
                counters[-1]['windows'][-1]['seconds'] = 60
            self.assertIsNone(common600_memory_pct(counters), change)

    def test_memory_missing_nonfinite_or_negative_values_stay_unknown(self):
        for value in (None, [], [float('nan'), 0, 0], [-1, 0, 0]):
            counters = self.counters()
            counters[-1]['windows'][-1]['DRAM_PCIe_read_write_GB_s_lower'] = value
            self.assertIsNone(common600_memory_pct(counters))


if __name__ == '__main__':
    unittest.main()
