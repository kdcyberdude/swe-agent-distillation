"""Reject mixed actor provenance, old episodes and incomplete fresh groups."""
import copy
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import k6_matched_cast_serial_input_binding_v1 as binding


class FreshK6InputTests(unittest.TestCase):
    def group(self):
        group = binding.LAB / 'experiments/REAL5K6MATCHEDCASTV1/group'
        owner = {'unit': 'grpo-lab-qatservicev93.service', 'main_pid': 194209,
            'main_start_ticks': 1940170, 'invocation_id': '97dffed62e804f758ffa57efe5f5c948',
            'cgroup': '/user.slice/actor93'}
        episodes = [{'attempt_index': index, 'seed': seed, 'status': 'complete',
            'run_dir': str(group / f'attempt_{index:02d}_seed_{seed}'), 'rollout_id': f'fixture-{index}',
            'optimizer_admission': False, 'complete_worker_native_HTTP_segment_join_verified': True,
            'docker_cleanup': {'reconciled': True}, 'service_before': owner, 'service_after': owner,
            'grader_version': 'fixture-grader', 'grader_image_id': 'fixture-image'}
            for index, seed in enumerate(binding.SEEDS)]
        ledger = {'schema_version': 1, 'status': 'complete', 'task_number': 5,
            'task': {'instance_id': 'fastapi_14301'}, 'seeds': binding.SEEDS, 'retry_limit': 0,
            'episode_timeout_seconds': 900, 'group_wall_seconds_max': 6000, 'attempts': episodes}
        return ledger, group, owner

    def test_six_fresh_and_one_owner(self):
        ledger, group, owner = self.group()
        self.assertEqual(len(binding.validate_group_shape(ledger, group, owner)), 6)
        for alteration in ('old_episode0', 'old_episode5', 'foreign_owner', 'unfinished', 'missing', 'reordered', 'duplicate', 'grader'):
            wrong = copy.deepcopy(ledger)
            if alteration.startswith('old_episode'):
                index = int(alteration[-1]); wrong['attempts'][index]['run_dir'] = str(
                    binding.LAB / f'experiments/REAL5K6CAPTUREV3/group/attempt_{index:02d}_seed_{binding.SEEDS[index]}')
            elif alteration == 'foreign_owner':
                wrong['attempts'][2]['service_before']['invocation_id'] = 'old92'; wrong['attempts'][2]['service_after']['invocation_id'] = 'old92'
            elif alteration == 'unfinished': wrong['attempts'][1]['status'] = 'running'
            elif alteration == 'missing': wrong['attempts'].pop()
            elif alteration == 'reordered': wrong['attempts'][1],wrong['attempts'][2] = wrong['attempts'][2],wrong['attempts'][1]
            elif alteration == 'duplicate': wrong['attempts'][1]['rollout_id'] = wrong['attempts'][0]['rollout_id']
            elif alteration == 'grader': wrong['attempts'][4]['grader_image_id'] = 'foreign'
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                binding.validate_group_shape(wrong, group, owner)

    def test_recovery_backlink_and_foreign_private_capture_are_rejected(self):
        _, group, _ = self.group(); directory = group / 'attempt_00_seed_2026092900'
        episode = {'complete_capture_join_path': str(directory / 'complete_capture_join_v2.json')}
        for joined in ({'immutable_recovery_baseline': {}},
                       {'worker': [{'path': str(binding.LAB / 'experiments/QATSERVICEV92/capture/worker-old.json'), 'sha256': '0'*64}]}):
            with patch.object(binding, 'pinned', return_value=Path('/fixture')), \
                    patch.object(binding.frozen.recovery, 'read_json', return_value=joined), self.assertRaises(ValueError):
                binding.joined_segments(directory, episode, {})

    def test_existing_capture_and_exclusive_publication_math_reused(self):
        self.assertIs(binding.write, binding.frozen.write)
        # The existing parser keeps the captured Kaggle revision and all actions.
        checkpoint = 'kaggle:captured-actor93'
        identity = {'task_id': 'fastapi_14301', 'rollout_id': 'fixture', 'policy_version': 'base',
            'policy_base': binding.MODEL, 'policy_precision': 'quantized', 'checkpoint_id': checkpoint, 'segment_index': 0}
        calls = [{**identity, 'prompt_token_ids': [2,5], 'completion_token_ids': [107,3,50],
            'selected_logprobs': [-.5,-.1,-.001], 'sampling': {'top_k': 0}}]
        requests = [{**identity, 'request_kind': 'agent', 'input_token_ids': [2,5], 'temperature': 1., 'top_p': 1.}]
        segments = binding.frozen.capture.segments_from_capture(requests,calls,[],checkpoint,
            task_id='fastapi_14301',rollout_id='fixture',summary_checkpoint=checkpoint,
            input_cap=30720,output_cap=2048,context=32768)
        self.assertEqual(segments[0]['input_ids'], [2,5,107,3,50])
        self.assertEqual(segments[0]['action_mask'], [False,False,True,True,True])
        self.assertEqual(segments[0]['old_logprobs'], [None,None,-.5,-.1,-.001])

    def test_cpu_only(self):
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main(verbosity=2)
