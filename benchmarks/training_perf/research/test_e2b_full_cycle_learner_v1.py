"""Cheap new-callback checks; reuse the core's existing objective/restore tests."""
import json
from pathlib import Path
import tempfile
import unittest

import e2b_full_cycle_learner_v1 as worker


class LearnerPreparationTests(unittest.TestCase):
    def test_failed_live_density_prevents_model_import_and_load(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'proof.json'
            path.write_text(json.dumps({'status': 'density_pilot_rejected', 'completed_rows': 1, 'expected_rows': 4}))
            packet = {'density_qualification': {'path': str(path), 'sha256': worker.sha(path)}}
            with self.assertRaisesRegex(ValueError, 'before a learner load'):
                worker.preflight(packet, {})

    def test_actual_group_identity_and_ceiling_checked_before_cuda(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'proof.json'
            path.write_text(json.dumps({'status': 'density_pilot_pass', 'completed_rows': 4, 'expected_rows': 4,
                'resident_actor_adapter_bytes_verified': True, 'effective_sampler_tap_measured': True}))
            packet = {'density_qualification': {'path': str(path), 'sha256': worker.sha(path)},
                'identity': {'epoch': 'e0'}, 'cycle_id': 'c0', 'learner_sequence_max': 8192, 'source_sha256': {}}
            document = {'actor_identity': packet['identity'], 'cycle_id': 'c0', 'rollouts': [
                {'segments': [{'input_ids': [1]*8192}]}]}
            worker.preflight(packet, document)
            document['rollouts'][0]['segments'][0]['input_ids'].append(1)
            with self.assertRaisesRegex(ValueError, '8192 learner ceiling'):
                worker.preflight(packet, document)

    def test_resume_state_covers_scalar_adam_step_and_bf16_bytes(self):
        import torch
        value = {'step': torch.tensor(1.), 'weights': torch.tensor([1., 2.], dtype=torch.bfloat16),
                 'params': [7, 2], 'hyperparameters': {'lr': 1e-5}}
        encoded = worker.represented_state(value)
        self.assertEqual(encoded, worker.represented_state({key: value[key] for key in reversed(value)}))
        value['weights'][1] = 3
        self.assertNotEqual(encoded, worker.represented_state(value))
        self.assertEqual(worker.sha(worker.CORE), worker.CORE_SHA)


if __name__ == '__main__':
    unittest.main()
