import json
import unittest
from unittest.mock import patch
import original_adk_control as control


class OriginalReplayTests(unittest.TestCase):
    def test_only_own_unique_mounts_are_cleanup_targets(self):
        rows = [dict(Id='owned', Mounts=[{'Source': str(control.RUNTIME / 'prepared')}]),
                dict(Id='other', Mounts=[{'Source': str(control.RUNTIME) + '-other/prepared'}]),
                dict(Id='unrelated', Mounts=[{'Source': '/alex/other_project'}])]
        with patch.object(control.subprocess, 'check_output', side_effect=['owned other unrelated', json.dumps(rows).encode()]):
            self.assertEqual(control.owned_containers(), ['owned'])

    def test_cpu_guard_stays_below_verified_95c_limit(self):
        sample = dict(v3v3=3.232, v5=4.8, v12=12.12, cpu_c=93, tctl_c=93.9,
                      dimm_a1_c=60, nvme_states=['live', 'live'], nvme_c=[55],
                      gpus=[dict(uuid=control.hardware.gpu_queue.UUIDS[i], temperature_c=65) for i in range(6)])
        self.assertIsNone(control.hardware.guard(sample))
        for changes in [dict(tctl_c=94), dict(cpu_c=94), dict(dimm_a1_c=78), dict(v3v3=3.04), dict(nvme_c=[70])]:
            self.assertIsNotNone(control.hardware.guard(dict(sample, **changes)))

    def test_replay_paths_resolve_to_expected_host_controller(self):
        self.assertTrue((control.ROOT / 'benchmarks/training_perf/inference_adk_qat_fork_run.py').is_file())


if __name__ == '__main__':
    unittest.main()
