"""Final cumulative owner capacity gate; CPU only, no live owner sampling."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'orchestration'))
import launch_BASE_shared_host_cycle_parent_v2 as parent


class FinalOwnerMemoryTests(unittest.TestCase):
    def test_final_peak_not_only_pre_backward_peak_controls_acceptance(self):
        owner = {'control_group': '/owned/test.service'}
        good = {'current_bytes': 70 * 2**30, 'peak_bytes': 160 * 2**30,
            'max_bytes': 192 * 2**30, 'cgroup': '/sys/fs/cgroup/owned/test.service'}
        with patch.object(parent.original, 'actual_memory', return_value=good):
            self.assertEqual(parent.accepted_final_memory(owner), good)
        for key, value in (('peak_bytes', 160 * 2**30 + 1), ('max_bytes', 193 * 2**30),
                ('cgroup', '/sys/fs/cgroup/another.service')):
            with patch.object(parent.original, 'actual_memory', return_value={**good, key: value}):
                with self.assertRaisesRegex(RuntimeError, 'Final actual whole-owner'):
                    parent.accepted_final_memory(owner)


if __name__ == '__main__':
    unittest.main()
