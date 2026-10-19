import unittest
import tempfile
from pathlib import Path
import sys
import reproduce

class GuardTests(unittest.TestCase):
    def setUp(self):
        self.sample = dict(v3v3=3.216, v12=12.12, v5=4.8, cpu_c=60,
                           dimm_a1_c=56, nvme_states=['live', 'live'], nvme_c=[46, 57])

    def test_normal(self):
        self.assertIsNone(reproduce.guard(self.sample))

    def test_early_voltage_abort(self):
        for key, value in [('v3v3', 3.136), ('v3v3', 2.928), ('v12', 11.3), ('v5', 4.74), ('v3v3', float('nan'))]:
            with self.subTest(key=key, value=value):
                self.assertIsNotNone(reproduce.guard(dict(self.sample, **{key: value})))

    def test_thermal_and_controller_abort(self):
        for key, value in [('cpu_c', 90), ('tctl_c', 90), ('dimm_a1_c', 78), ('nvme_c', [70]), ('nvme_states', ['dead', 'live'])]:
            with self.subTest(key=key):
                self.assertIsNotNone(reproduce.guard(dict(self.sample, **{key: value})))

    def test_missing_sensor_fails_closed(self):
        del self.sample['v3v3']
        with self.assertRaises(KeyError):
            reproduce.guard(self.sample)

    def test_disk_access_is_read_only(self):
        cmd = reproduce.load_command('ssd', 'test')
        self.assertIn('/dev/nvme0n1:/dev/nvme0n1:r', cmd)
        self.assertIn('if=/dev/nvme0n1', cmd)
        self.assertIn('of=/dev/null', cmd)
        self.assertIn('iflag=direct', cmd)
        self.assertIn('30', cmd)

    def test_kernel_failure_detection(self):
        for line in ['nvme nvme0: controller is down', 'nvme nvme0: I/O 24 timeout',
                     'EXT4-fs error: journal aborted', 'NVRM: Xid 79']:
            self.assertIsNotNone(reproduce.ERROR.search(line))

    def test_gpu_exclusion_and_uuid_binding(self):
        with self.assertRaises(ValueError):
            reproduce.load_command('gpu6', 'test')
        command = reproduce.load_command('gpu2', 'test')
        self.assertIn('device=GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', command)
        self.assertIsNotNone(reproduce.guard(dict(self.sample, gpu_temp_c=80)))

    def test_root_read_is_read_only(self):
        command = reproduce.load_command('ssdroot', 'test')
        self.assertIn('/dev/nvme1n1:/dev/nvme1n1:r', command)
        self.assertIn('if=/dev/nvme1n1', command)
        self.assertIn('of=/dev/null', command)

    def test_shared_lease_api(self):
        sys.path.insert(0, str(reproduce.HERE.parents[4] / 'training_perf'))
        import gpu_queue
        with tempfile.TemporaryDirectory() as path:
            with gpu_queue.reservation(Path(path), [2]) as fds:
                self.assertEqual(len(fds), 2)
                with self.assertRaises(BlockingIOError):
                    with gpu_queue.reservation(Path(path), [2]):
                        pass

    def test_combined_read_stays_read_only(self):
        command = reproduce.load_command('gpu3ssd', 'test')
        self.assertIn('/dev/nvme0n1:/dev/nvme0n1:r', command)
        self.assertIn('DIAG_READ_NVME=1', command)
        self.assertIn('device=' + reproduce.GPU_UUIDS['gpu3'], command)

if __name__ == '__main__':
    unittest.main()
