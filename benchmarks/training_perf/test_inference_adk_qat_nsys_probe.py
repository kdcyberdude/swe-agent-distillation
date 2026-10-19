import os
from pathlib import Path
import unittest
from unittest.mock import patch

import inference_adk_qat_nsys_probe as probe


class NsysProbeTests(unittest.TestCase):
    def test_unleased_or_wrong_device_is_rejected_before_docker(self):
        for visible in ('', probe.UUIDS[1], ','.join(probe.UUIDS)):
            with self.subTest(visible=visible), patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible):
                with self.assertRaises(ValueError):
                    probe.docker_command(Path('/prepared'), Path('/output'))

    def test_selected_uuid_and_bounded_container(self):
        with patch.dict(os.environ, CUDA_VISIBLE_DEVICES=probe.UUIDS[0]), patch('os.sched_getaffinity', return_value={2, 4}):
            command = probe.docker_command(Path('/prepared'), Path('/output'))
        self.assertEqual(command[command.index('--gpus')+1], 'device='+probe.UUIDS[0])
        self.assertIn('CUDA_VISIBLE_DEVICES='+probe.UUIDS[0], command)
        for required in ('--network=none', '--read-only', '--cap-drop=ALL', '--memory=3500m', '--cpus=2', '--cpuset-cpus=2,4'):
            self.assertIn(required, command)
        self.assertNotIn('--privileged', command)


if __name__ == '__main__':
    unittest.main()
