"""BASE continuation uses fresh ordered seeds and only genuine uniform prior groups."""
import argparse
from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import launch_fresh_grounded_K6_base_task5_24_campaign_parent_v1 as launcher
import test_fresh_grounded_K6_task5_24_collector_v2 as previous


class BaseCampaign(unittest.TestCase):
    def args(self, iteration=2):
        plan = launcher.iteration_plan()[iteration]
        return argparse.Namespace(id=launcher.collection_id(iteration), task='fastapi_14301', iteration=iteration,
            seed_base=plan['seeds'][0], parallel_attempts=2, episode_seconds=3000, model_receipt=None)

    def binding(self):
        return previous.FreshTask5Fallback().binding()

    def test_next_BASE_group_uses_fresh490_seeds_same_checkpoint_and_no_fake_adapter_or_step(self):
        initial = launcher.build(self.args(1), self.binding())
        next_group = launcher.build(self.args(2), self.binding())
        self.assertEqual(next_group['prespecified_six_seeds'], list(range(2026100490, 2026100496)))
        self.assertFalse(set(initial['prespecified_six_seeds']) & set(next_group['prespecified_six_seeds']))
        self.assertEqual(next_group['binding']['policy'], initial['binding']['policy'])
        self.assertEqual((next_group['training_iteration'], next_group['expected_optimizer_updates']), (2, 0))
        self.assertFalse(next_group['optimizer_admission'])
        for row in next_group['episodes']:
            argv = row['argv']
            for flag, expected in (('--max-steps', '24'), ('--max-output-tokens', '2048'),
                ('--compaction-threshold', '8192'), ('--context', '32768'), ('--policy-version', 'base')):
                self.assertEqual(argv[argv.index(flag) + 1], expected)
            self.assertNotIn('--adapter', argv)
        for iteration in (6, 3, 1, 2):
            group = launcher.build(self.args(iteration), self.binding())
            self.assertEqual(group['prespecified_six_seeds'], launcher.iteration_plan()[iteration]['seeds'])
            self.assertEqual(group['binding']['policy']['version'], 'base')

    def test_wrong_seed_iteration_order_ID_or_updated_policy_refused(self):
        for field, value in (('seed_base', 2026100480), ('iteration', 3), ('id', 'FRESHHEADK6FASTAPI5BOOT3')):
            args = self.args(2); setattr(args, field, value)
            with self.assertRaisesRegex(ValueError, 'Exact BASE campaign'): launcher.build(args, self.binding())
        binding = self.binding(); binding['policy'] = {'version': 'native-p1', 'alias': 'CPU-updated', 'checkpoint': 'b' * 64}
        with self.assertRaisesRegex(ValueError, 'all3PP adapter proof'): launcher.build(self.args(), binding)

    def fixture(self, reward=0):
        prior = launcher.build(self.args(1), self.binding())
        directory = LAB / 'experiments' / prior['id']
        episodes, raw = [], {}
        for index, planned in enumerate(prior['episodes']):
            path = Path(planned['output_directory']) / 'result.json'
            episodes.append({'status': 'complete', 'rollout_index': index, 'seed': planned['seed'],
                'reward': reward, 'resolved': bool(reward), 'grader_version': 'CPU-grader', 'grader_image_id': 'CPU-image',
                'original_terminal_receipt': {'path': str(path), 'sha256': 'b' * 64}})
            raw[path] = {'status': 'complete', 'policy_version': 'base', 'sampling': {'seed': planned['seed']},
                'verification': {'resolved': bool(reward)}, 'grader_version': 'CPU-grader', 'grader_image_id': 'CPU-image'}
        result = {'status': 'complete_capture', 'iteration': 1, 'planned_attempts': 6, 'terminal_attempts': 6,
            'retry_count': 0, 'episodes': episodes}
        return {directory / 'manifest.json': prior, directory / 'result.json': result, **raw}, result

    def test_actual_prior_gate_accepts_allzero_or_allone_and_refuses_mixed_incomplete_or_wrong_order(self):
        manifest = launcher.build(self.args(), self.binding())
        for reward in (0, 1):
            rows, result = self.fixture(reward)
            load, sha = launcher.c.load, launcher.c.sha
            with (patch.object(launcher.c, 'load', side_effect=lambda path: load(path) if Path(path) == launcher.PLAN else rows[Path(path)]),
                patch.object(launcher.c, 'sha', side_effect=lambda path: sha(path) if Path(path) == launcher.PLAN else 'b' * 64)):
                self.assertEqual(len(launcher.previous_base_iteration(manifest)), 8)
                original = deepcopy(result)
                result['episodes'][0]['reward'] = 1 - reward; result['episodes'][0]['resolved'] = not bool(reward)
                with self.assertRaisesRegex(ValueError, 'zero-variance prior'): launcher.previous_base_iteration(manifest)
                result.clear(); result.update(deepcopy(original)); result['status'] = 'incomplete_capture'
                with self.assertRaisesRegex(ValueError, 'zero-variance prior'): launcher.previous_base_iteration(manifest)
                result.clear(); result.update(deepcopy(original)); result['iteration'] = 2
                with self.assertRaisesRegex(ValueError, 'zero-variance prior'): launcher.previous_base_iteration(manifest)

    def test_raw_original_grade_and_seed_mutation_are_rejected_before_live_owner_checks(self):
        manifest = launcher.build(self.args(), self.binding()); rows, result = self.fixture()
        raw_path = Path(result['episodes'][0]['original_terminal_receipt']['path'])
        load, sha = launcher.c.load, launcher.c.sha
        with (patch.object(launcher.c, 'load', side_effect=lambda path: load(path) if Path(path) == launcher.PLAN else rows[Path(path)]),
            patch.object(launcher.c, 'sha', side_effect=lambda path: sha(path) if Path(path) == launcher.PLAN else 'b' * 64),
            patch.object(launcher, '_base_campaign_bind', return_value={'CPU_original_live_gates': True}) as gate):
            self.assertEqual(len(launcher.bind_live(manifest, LAB / 'CPU-binding.json')), 9)
            gate.assert_called_once()
            rows[raw_path]['verification']['resolved'] = True
            with self.assertRaisesRegex(ValueError, 'Original independently graded'): launcher.bind_live(manifest, LAB / 'CPU-binding.json')
            self.assertEqual(gate.call_count, 1)
            rows[raw_path]['verification']['resolved'] = False; rows[raw_path]['sampling']['seed'] += 1
            with self.assertRaisesRegex(ValueError, 'Original independently graded'): launcher.bind_live(manifest, LAB / 'CPU-binding.json')


if __name__ == '__main__':
    unittest.main()
