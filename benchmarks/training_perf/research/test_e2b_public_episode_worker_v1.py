"""Targeted collector admission checks; no Docker, model, HTTP or CUDA work."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import e2b_public_episode_worker_v1 as worker
from e2b_public_episode_v1 import sha


class CollectorAdmissionTests(unittest.TestCase):
    def test_failed_density_stops_before_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            proof = Path(directory)/'proof.json'
            proof.write_text(json.dumps({'status': 'density_pilot_rejected'}))
            packet = {'identity': {}, 'cycle_id': 'fresh',
                      'density_qualification': {'path': str(proof), 'sha256': sha(proof)}}
            with patch.object(worker, 'collect_attempt') as collect, \
                    self.assertRaisesRegex(ValueError, 'qualify before a learner load'):
                worker.run(packet, 0, Path(directory)/'unused')
            collect.assert_not_called()

    def test_actual_resident_epoch_required(self):
        identity = {'actor_worker_pid': 123, 'adapter_sha256': 'hash', 'adapter_id': 7}
        witness = {'kind': 'e2b_actor_resident_buffers_v1', 'worker_pid': 123,
                   'adapter_sha256': 'hash', 'adapter_id': 7,
                   'adapter_projection_count': 50, 'actual_adapter_bytes_loaded': True}
        self.assertTrue(worker.resident_matches(witness, identity))
        for field, value in (('worker_pid', 124), ('adapter_sha256', 'other'),
                             ('adapter_id', 8), ('actual_adapter_bytes_loaded', False)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                worker.resident_matches({**witness, field: value}, identity)


if __name__ == '__main__':
    unittest.main()
