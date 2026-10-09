import importlib.util
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent))
spec = importlib.util.spec_from_file_location("prefix_reader", Path(__file__).with_name("sft_pm_prefix_readout_v1.py"))
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)


def sample(index, start, end):
    return {"type": "sample", "index": index, "start_cpu_ns": start, "end_cpu_ns": end,
            "discard_first": index == 0, "metric_values_bytes": [2, 3, 5]}


class PrefixTests(unittest.TestCase):
    def test_rank_boundary_brackets_and_unknown_remainder(self):
        start = {"monotonic_before_ns": 10, "monotonic_after_ns": 12, "energy_monotonic_seconds": 11e-9}
        stop = {"monotonic_before_ns": 100, "monotonic_after_ns": 103, "energy_monotonic_seconds": 101e-9}
        window = reader.rank_window(start, stop)
        self.assertEqual(window["update_duration_ns_bounds"], [88, 93])
        rows = [sample(0, 100, 105), sample(1, 112, 120), sample(2, 120, 130), sample(3, 132, 140)]
        reader.pm.validate_samples(rows)
        roi = reader.prefix_roi(rows, window, {"offset_min_cpu_minus_monotonic_ns": 100,
                                               "offset_max_cpu_minus_monotonic_ns": 102})
        self.assertEqual((roi["sample_first_index"], roi["sample_last_index"]), (2, 3))
        self.assertEqual((roi["total_bytes"], roi["covered_ns"], roi["internal_gap_ns"]), (10, 18, 2))
        self.assertAlmostEqual(roi["total_gb_s"], 10 / 18)
        self.assertEqual(roi["uncovered_roi_ns_under_constant_offset_model"], 70)
        for key in ("whole_update_bytes", "uncaptured_remainder_bytes", "uncaptured_remainder_dram_gb_s", "whole_update_dram_gb_s"):
            self.assertIsNone(roi[key])

    def test_large_epoch_integer_clock_keeps_uncertain_sample_out(self):
        epoch = 1791398345000000000
        rows = [sample(0, epoch + 1, epoch + 5), sample(1, epoch + 11, epoch + 20), sample(2, epoch + 20, epoch + 30)]
        roi = reader.prefix_roi(rows, {"certain_start_ns": 10, "certain_end_ns": 50},
                                {"offset_min_cpu_minus_monotonic_ns": epoch, "offset_max_cpu_minus_monotonic_ns": epoch + 2})
        self.assertEqual(roi["sample_first_index"], 2)
        self.assertEqual(roi["total_bytes"], 5)

    def test_wrong_energy_clock_or_reversed_boundary_rejected(self):
        start = {"monotonic_before_ns": 10, "monotonic_after_ns": 12, "energy_monotonic_seconds": 1.}
        stop = {"monotonic_before_ns": 100, "monotonic_after_ns": 103, "energy_monotonic_seconds": 101e-9}
        with self.assertRaisesRegex(ValueError, "outside"):
            reader.rank_window(start, stop)
        start.update(monotonic_before_ns=200, monotonic_after_ns=203, energy_monotonic_seconds=201e-9)
        with self.assertRaisesRegex(ValueError, "positive"):
            reader.rank_window(start, stop)

    def test_overflow_and_multipass_rejected(self):
        records = [{"type": "config", "num_passes": 2, "availability_verified_on_device": True}]
        with self.assertRaisesRegex(ValueError, "single-pass"):
            reader.capture_integrity(records)
        records = [{"type": "config", "num_passes": 1, "availability_verified_on_device": True},
                   {"type": "sampling_disabled", "success": True},
                   {"type": "decode", "return_code": 0, "overflow": 1, "stop_reason": 0}]
        with self.assertRaisesRegex(ValueError, "Overflow"):
            reader.capture_integrity(records)

    def test_raw_gap_or_byte_denominator_disagreement_rejected(self):
        rows = [sample(0, 1, 2), sample(1, 3, 7), sample(2, 9, 15)]
        records = [{"type": "config", "num_passes": 1, "availability_verified_on_device": True},
                   {"type": "sampling_disabled", "success": True},
                   {"type": "decode", "return_code": 0, "overflow": 0, "stop_reason": 0}, *rows,
                   {"type": "summary", "accepted_samples": 2, "incomplete_trailing_samples": 0,
                    "read_bytes": 4, "write_bytes": 6, "total_bytes": 10, "covered_ns": 10,
                    "gap_ns": 2, "covered_dram_gb_s": 1.}]
        self.assertEqual(reader.capture_integrity(records)[1]["total_bytes"], 10)
        records[-1]["gap_ns"] = 0
        with self.assertRaisesRegex(ValueError, "accounting"):
            reader.capture_integrity(records)


if __name__ == "__main__":
    unittest.main()
