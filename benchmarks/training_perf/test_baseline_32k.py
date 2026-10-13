import copy
import unittest

from baseline_32k import common600_memory_pct, small_sft_candidate_card, sustained_mfu_status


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

    def candidate(self):
        measured = self.measurement()
        measured.update(schema='small_sft_closed600_readout_v1',
            performance_milestone_over10_qualified=True, operation_numerical_qualified=True,
            matched_update17_heldout_pilot_pass=True, counters=self.counters(), updates=29,
            ingress_witnesses=[dict(utc_ns=1_000_000_000)],
            numerical_scope='Operation only', quality_scope='Held-out pilot only', heldout_quality={})
        for device in measured['counters']:
            for window in device['windows']:
                window['DRAM_PCIe_read_write_GB_s_upper'] = [130, 1, 1]
        measured['energy'] = dict(scope='Same common windows', windows=[dict(index=index,
            watts_lower=2000, watts_upper=2010, joules_lower=2000 * seconds, joules_upper=2010 * seconds)
            for index, seconds in [(None, 600), *[(index, 60) for index in range(10)]]])
        return measured

    def test_candidate_requires_numerical_pilot_and_sustained_gates(self):
        for key in ('performance_milestone_over10_qualified', 'operation_numerical_qualified',
                    'matched_update17_heldout_pilot_pass'):
            measured = self.candidate()
            measured[key] = False
            self.assertIsNone(small_sft_candidate_card(measured, '/evidence'))
        measured = self.candidate()
        measured['useful_FLOPs']['windows'][0]['full_six']['MFU_lower_pct'] = 9.9
        self.assertIsNone(small_sft_candidate_card(measured, '/evidence'))

    def test_candidate_preserves_common_window_ranges_without_midpoints(self):
        card = small_sft_candidate_card(self.candidate(), '/evidence')
        self.assertIsNone(card['average_power_watts'])
        self.assertEqual(card['average_power_range'], [2000, 2010])
        self.assertEqual(card['common600_energy_joules'], [1200000, 1206000])
        self.assertEqual([len(card['charts'][key]) for key in ('mfu', 'bandwidth', 'power')], [10, 30, 10])
        self.assertEqual(card['charts']['power'][0]['at'], '1970-01-01T00:01:01+00:00')
        self.assertTrue(all(row['value'] is None for rows in card['charts'].values() for row in rows))
        self.assertFalse(card['broader'])


if __name__ == '__main__':
    unittest.main()
