import importlib.util
from pathlib import Path
import unittest
spec = importlib.util.spec_from_file_location("pm_readout", Path(__file__).with_name("pm_byte_readout_v1.py"))
reader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reader)

def sample(index, start, end, read=2, write=3):
    return {"index": index, "start_cpu_ns": start, "end_cpu_ns": end, "discard_first": index == 0, "metric_values_bytes": [read, write, read + write]}

class ReadoutTests(unittest.TestCase):
    def test_envelope_and_exact_integer_alignment(self):
        epoch = 1791398345000000000
        anchors = [{"name": name, "monotonic_before_ns": t, "monotonic_after_ns": t + 2, "cupti_ns": epoch + t + 1}
                   for name, t in zip(["before_start", "ready_after_discarded_guard", "after_stop"], [10, 20, 50])]
        bounds = reader.clock_envelope(anchors)
        self.assertEqual(bounds["uncertainty_envelope_ns"], 2)
        rows = [sample(0, epoch + 5, epoch + 10), sample(1, epoch + 10, epoch + 20),
                sample(2, epoch + 20, epoch + 30), sample(3, epoch + 33, epoch + 40), sample(4, epoch + 40, epoch + 50)]
        reader.validate_samples(rows)
        roi = reader.select_roi(rows, 19, 42, bounds)
        self.assertEqual((roi["sample_first_index"], roi["sample_last_index"]), (2, 3))
        self.assertEqual((roi["total_bytes"], roi["covered_ns"], roi["internal_gap_ns"]), (10, 17, 3))

    def test_uncertain_boundary_excluded(self):
        bounds = {"offset_min_cpu_minus_monotonic_ns": 100, "offset_max_cpu_minus_monotonic_ns": 102}
        rows = [sample(0, 100, 101), sample(1, 111, 112), sample(2, 112, 121)]
        reader.validate_samples(rows)
        roi = reader.select_roi(rows, 10, 30, bounds)
        self.assertEqual(roi["sample_count"], 1)
        self.assertEqual(roi["sample_first_index"], 2)

    def test_nonmonotonic_or_wrong_bytes_rejected(self):
        with self.assertRaises(ValueError):
            reader.validate_samples([sample(0, 1, 3), sample(1, 2, 4)])
        bad = sample(0, 1, 3)
        bad["metric_values_bytes"][2] = 9
        with self.assertRaises(ValueError):
            reader.validate_samples([bad])

    def test_unverified_clock_drift_rejected(self):
        anchors = [{"name": name, "monotonic_before_ns": t, "monotonic_after_ns": t + 2, "cupti_ns": 100 + t + (10 if t == 50 else 1)}
                   for name, t in zip(["before_start", "ready_after_discarded_guard", "after_stop"], [10, 20, 50])]
        with self.assertRaisesRegex(ValueError, "constant offset"):
            reader.clock_envelope(anchors)

if __name__ == "__main__":
    unittest.main()
