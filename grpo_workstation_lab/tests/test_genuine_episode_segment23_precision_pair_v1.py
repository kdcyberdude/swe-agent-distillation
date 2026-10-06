import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/adapters'))
import genuine_episode_segment23_precision_pair_v1 as candidate


class ActualSegmentPairChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / 'grpo_workstation_lab/experiments/GENUINEEPISODEWORLD3REPLAY1/manifest.json'
        manifest = candidate.read_json(path)
        parent = candidate.read_json(manifest['capture_parent_manifest'])
        cls.episode = candidate.previous.complete_episode(manifest['episodes'][0], parent, manifest['source_sha256'])

    def test_actual_completed_join_segment_selection(self):
        episode, case = candidate.selected_episode([self.episode])
        self.assertEqual(episode['complete_capture_join_sha256'],
                         'e44f2250db41415dbcfdece5a4eedde61bf6515070f1445a67618a69490e0a40')
        self.assertEqual(case['native_request_id'], 'chatcmpl-873ede6fab7c2841-8f24f0a2')
        self.assertEqual((len(case['prompt']), len(case['generated'])), (13722, 935))
        self.assertLessEqual(len(case['prompt']) + len(case['generated']), 32768)
        self.assertEqual(case['generated'][201], 107)
        self.assertNotIn('torch', sys.modules)  # CPU evidence/parser only; no CUDA/framework imported.

    def test_mismatched_original_segment_or_action_rejected(self):
        for mutate in (lambda e: e.update(attempt_index=1),
                       lambda e: e['segments'][23].update(segment_index=22),
                       lambda e: e['segments'][23]['generated'].__setitem__(201, 108),
                       lambda e: e['segments'][23]['action_positions'].__setitem__(201, 13922)):
            episode = copy.deepcopy(self.episode)
            mutate(episode)
            with self.assertRaises(ValueError):
                candidate.selected_episode([episode])


if __name__ == '__main__':
    unittest.main()
