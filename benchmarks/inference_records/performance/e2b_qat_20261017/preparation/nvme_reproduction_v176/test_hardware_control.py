import unittest
import hardware_control as control
import ssd_read


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.sample = dict(v3v3=3.232, v5=4.8, v12=12.12, cpu_c=60, tctl_c=60,
                           dimm_a1_c=60, nvme_states=['live', 'live'], nvme_c=[50, 57],
                           gpus=[dict(uuid=control.gpu_queue.UUIDS[i], temperature_c=50) for i in range(6)])

    def test_small_excursion_is_retained_warning(self):
        self.sample.update(v3v3=3.136, v5=4.728)
        self.assertIsNone(control.guard(self.sample))
        self.assertEqual(control.warnings(self.sample), ['v5'])

    def test_hard_stops(self):
        for key, value in [('v3v3', 3.04), ('v5', 4.49), ('v12', 11.3),
                           ('cpu_c', 90), ('dimm_a1_c', 78), ('nvme_c', [70]),
                           ('nvme_states', ['dead', 'live']), ('v3v3', float('nan'))]:
            with self.subTest(key=key):
                self.assertIsNotNone(control.guard(dict(self.sample, **{key: value})))

    def test_all_six_bound_by_uuid_without_gpu6(self):
        commands = control.load_commands('fryer', 'test', 60, 'sha256:test')
        self.assertEqual(len(commands), 6)
        for i, (_, command) in enumerate(commands):
            self.assertIn('device=' + control.gpu_queue.UUIDS[i], command)
            self.assertNotIn('device=' + control.gpu_queue.EXCLUDED_UUID, command)
            self.assertIn('--network', command)
            self.assertIn('--read-only', command)
            self.assertIn('60', command)
            self.assertEqual(command[command.index('--use-bf16') + 1], 'true')
            self.assertIn('/diag/gpu-fryer', command)

    def test_cpu_uses_46_workers_and_verification(self):
        commands = control.load_commands('cpu', 'test', 30, 'sha256:test')
        self.assertEqual(len(commands), 1)
        self.assertIn('46', commands[0][1])
        self.assertIn('--verify', commands[0][1])
        self.assertIn('30s', commands[0][1])

    def test_cpu_busy_excludes_waiting_and_guest_double_count(self):
        result = control.cpu_delta({'cpu': [0] * 8}, {'cpu': [30, 0, 20, 40, 10, 0, 0, 0]})
        self.assertEqual(result['cpu']['busy_percent'], 50)
        self.assertEqual(result['cpu']['iowait_percent'], 10)

    def test_missing_gpu_or_gpu6_fails_closed(self):
        self.sample['gpus'].pop()
        self.assertIsNotNone(control.guard(self.sample))

    def test_storage_control_cannot_write_block_device(self):
        command = control.load_commands('ssd', 'test', 60, None)[0][1]
        self.assertIn('/dev/nvme0n1:/dev/nvme0n1:r', command)
        self.assertNotIn('--gpus', command)
        commands = ssd_read.commands(60)
        self.assertEqual(len(commands), 8)
        for argv in commands:
            self.assertIn('of=/dev/null', argv)
            self.assertIn('if=/dev/nvme0n1', argv)
            self.assertIn('iflag=direct', argv)
        with self.assertRaises(ValueError):
            ssd_read.commands(3600)


if __name__ == '__main__':
    unittest.main()
