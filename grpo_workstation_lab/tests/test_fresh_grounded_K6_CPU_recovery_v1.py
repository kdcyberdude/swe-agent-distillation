"""CPU finalization keeps the six original actions and failures unchanged."""
import copy
import json
from pathlib import Path
import sys
import unittest

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import fresh_grounded_K6_group_CPU_recovery_v1 as finalizer
import test_resum_grpo_training_v1 as fixtures


class SavedGroupRecovery(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ReSumTraining()
        self.fixture.setUp()
        self.records = self.fixture.records()
        binding = self.fixture.binding(self.records)
        self.episodes = binding['episodes']
        for item in self.episodes:
            index = item['rollout_index']
            item.update(status='complete', snapshot_identity=['same-head', 'same-base'],
                grader_version='version', grader_image_id='immutable-image', policy_checkpoint='a' * 64,
                request_ids=['original-request-%d' % index],
                original_collection_error_preserved={'original_failure_counted': True},
                all_agent_cases=[case for case in binding['all_agent_cases'] if case['rollout_index'] == index])
        self.manifest = {'instance_id': 'rich_4070', 'legacy_development_exposure_preserved': True,
            'binding': {'policy': {'version': 'base', 'checkpoint': 'a' * 64}},
            'episodes': [{'seed': 1000 + index} for index in range(6)]}
        self.path = self.fixture.directory / 'manifest.json'
        self.path.write_text(json.dumps(self.manifest))

    def tearDown(self):
        self.fixture.tearDown()

    def test_all_original_rewards_actions_and_errors_remain(self):
        before = copy.deepcopy(self.episodes)
        group = finalizer.complete_binding(self.manifest, self.episodes, self.path)
        self.assertEqual(self.episodes, before)
        self.assertEqual(finalizer.records_from_binding(group, 'a' * 64), self.records)
        self.assertEqual([item['reward'] for item in group['episodes']], [0, 0, 0, 1, 0, 0])
        self.assertEqual(sum(item['failure_counted'] for item in group['episodes']), 5)
        self.assertTrue(all(item['original_collection_error_preserved']['original_failure_counted']
                            for item in group['episodes']))

    def test_partial_group_or_reordered_seed_is_rejected(self):
        with self.assertRaises(ValueError):
            finalizer.complete_binding(self.manifest, self.episodes[:5], self.path)
        self.episodes[0]['seed'] = 1001
        with self.assertRaises(ValueError):
            finalizer.complete_binding(self.manifest, self.episodes, self.path)

    def test_reused_request_or_changed_checkpoint_is_rejected(self):
        original_id = self.episodes[1]['request_ids']
        self.episodes[1]['request_ids'] = self.episodes[0]['request_ids']
        with self.assertRaises(ValueError):
            finalizer.complete_binding(self.manifest, self.episodes, self.path)
        self.episodes[1]['request_ids'] = original_id
        self.episodes[1]['policy_checkpoint'] = 'b' * 64
        with self.assertRaises(ValueError):
            finalizer.complete_binding(self.manifest, self.episodes, self.path)


if __name__ == '__main__':
    unittest.main()
