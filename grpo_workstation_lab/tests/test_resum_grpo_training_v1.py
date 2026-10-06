"""CPU regression checks for compacted objective and actual no-step behavior."""
import copy
from contextlib import redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB / 'adapters'))
import resum_grpo_training_v1 as learner


class TablePolicy(torch.nn.Module):
    """Small differentiable logits; prompt tokens still condition action scores."""
    def __init__(self):
        super().__init__()
        self.table = torch.nn.Parameter(torch.linspace(-.2, .2, 32 * 32).reshape(32, 32))
        self.lm_head = torch.nn.Identity()
        self.config = SimpleNamespace(final_logit_softcapping=None)

    def forward(self, ids):
        return self.table[ids]


class ReSumTraining(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.policy = TablePolicy()
        self.cuda_before = torch.cuda.is_initialized()
        self.group_before = learner._GROUP

    def tearDown(self):
        learner._GROUP = self.group_before
        self.assertEqual(torch.cuda.is_initialized(), self.cuda_before)
        self.temporary.cleanup()

    def records(self, *, compacted=True, calls_per_rollout=None, rewards=None):
        rewards = [0, 0, 0, 1, 0, 0] if rewards is None else rewards
        records = []
        for index in range(6):
            layout = ([(0, 1), (0, 3), (1, 2 + index)] if compacted else [(0, 1), (0, 3 + index)])
            if calls_per_rollout is not None:
                layout = [(0, 1)] * calls_per_rollout
            segments, counts = [], []
            for call_index, (interval, actions) in enumerate(layout):
                prompt = [1, 10 + index]
                generated = [2 + i % 4 for i in range(actions)]
                ids = prompt + generated
                positions = torch.arange(len(prompt), len(ids))
                with torch.no_grad():
                    scores = learner.old.resum.selected_logprobs(self.policy(torch.tensor([ids])).squeeze(0),
                        self.policy.lm_head, torch.tensor(ids), positions, chunk_size=128, softcap=None).tolist()
                segments.append({'input_ids': ids, 'action_mask': [False] * len(prompt) + [True] * len(generated),
                    'old_logprobs': [None] * len(prompt) + scores, 'resum_segment_index': interval})
                counts.append({'input_tokens': len(prompt), 'output_tokens': len(generated)})
            records.append({'task_id': 'rich_4070', 'rollout_id': 'attempt-%d' % index,
                'policy_version': 'base', 'policy_base': learner.BASE.name, 'policy_precision': 'quantized',
                'policy_checkpoint': 'a' * 64, 'base_checkpoint_sha256': 'a' * 64,
                'reward': rewards[index], 'reward_source': 'grader:version:immutable-image',
                'segments': segments, 'request_token_counts': counts})
        return records

    def validate(self, records):
        path = self.directory / 'prepared_rollouts.json'
        path.write_text(json.dumps(records))
        return learner.validate_rollouts(path, 'base', 'a' * 64, 32768)

    def binding(self, records):
        episodes, cases = [], []
        for index, record in enumerate(records):
            actions = sum(c['output_tokens'] for c in record['request_token_counts'])
            episodes.append({'rollout_index': index, 'seed': 1000 + index,
                'rollout_id': record['rollout_id'], 'resolved': bool(record['reward']),
                'reward': record['reward'], 'all_agent_calls': len(record['segments']),
                'all_agent_actions': actions, 'original_terminal_receipt': {'status': 'error'},
                'recovered_capture_receipt': {'grader_version': 'version', 'grader_image_id': 'immutable-image'}})
            for call_index, (segment, counts) in enumerate(zip(record['segments'], record['request_token_counts'])):
                prompt = counts['input_tokens']
                cases.append({'rollout_index': index, 'seed': 1000 + index, 'rollout_id': record['rollout_id'],
                    'segment_index': len(cases), 'episode_segment_index': call_index,
                    'resum_segment_index': segment['resum_segment_index'], 'prompt': segment['input_ids'][:prompt],
                    'generated': segment['input_ids'][prompt:], 'server_scores': segment['old_logprobs'][prompt:],
                    'action_positions': list(range(prompt, len(segment['input_ids'])))})
        return {'synthetic': False, 'partition': 'train', 'validation_only': False,
            'planned_rollouts': 6, 'instance_id': 'rich_4070', 'policy_version': 'base',
            'checkpoint_id': 'a' * 64, 'episodes': episodes, 'all_agent_cases': cases,
            'total_raw_agent_calls': len(cases), 'total_raw_agent_actions': sum(e['all_agent_actions'] for e in episodes)}

    def test_unequal_compaction_intervals_match_independent_objective_gradient(self):
        rollouts = self.validate(self.records())
        advantages = learner.old.resum.rollout_advantages(rollouts)
        actual = sum(learner.paper_segment_loss(self.policy, r, s, advantages[(r.task_id, r.rollout_id)], 'cpu')
            for r in rollouts for s in r.segments)
        # Construct the independent objective by flattening generated logprobs
        # inside each logical interval, then averaging those interval means.
        interval_terms = []
        for r in rollouts:
            for interval in (0, 1):
                ratios = []
                for s in r.segments:
                    if s.resum_segment_index != interval:
                        continue
                    for position, active in enumerate(s.action_mask):
                        if active:
                            row = self.policy.table[s.input_ids[position - 1]]
                            score = torch.log_softmax(row, dim=-1)[s.input_ids[position]]
                            ratios.append(torch.exp(score - s.old_logprobs[position]))
                interval_terms.append(-advantages[(r.task_id, r.rollout_id)] * torch.stack(ratios).mean())
        expected = torch.stack(interval_terms).mean()
        actual_grad = torch.autograd.grad(actual, self.policy.table, retain_graph=True)[0]
        expected_grad = torch.autograd.grad(expected, self.policy.table)[0]
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual_grad, expected_grad)
        old_loss = sum(learner.old.episode_segment_loss(self.policy, r, s,
            advantages[(r.task_id, r.rollout_id)], 'cpu') for r in rollouts for s in r.segments)
        old_grad = torch.autograd.grad(old_loss, self.policy.table)[0]
        self.assertGreater(float((actual_grad - old_grad).abs().max()), 1e-4)
        self.assertAlmostEqual(advantages[('rich_4070', 'attempt-3')], math.sqrt(5))
        self.assertAlmostEqual(advantages[('rich_4070', 'attempt-0')], -1 / math.sqrt(5))

    def test_no_compaction_matches_last_working_loss(self):
        rollouts = self.validate(self.records(compacted=False))
        advantages = learner.old.resum.rollout_advantages(rollouts)
        current = sum(learner.paper_segment_loss(self.policy, r, s, advantages[(r.task_id, r.rollout_id)], 'cpu')
            for r in rollouts for s in r.segments)
        frozen = sum(learner.old.episode_segment_loss(self.policy, r, s,
            advantages[(r.task_id, r.rollout_id)], 'cpu') for r in rollouts for s in r.segments)
        torch.testing.assert_close(current, frozen)
        torch.testing.assert_close(torch.autograd.grad(current, self.policy.table)[0],
            torch.autograd.grad(frozen, self.policy.table)[0])

    def test_complete_270_call_group_and_mask_refusal(self):
        records = self.records(calls_per_rollout=45)
        rollouts = self.validate(records)
        self.assertEqual(sum(len(r.segments) for r in rollouts), 270)
        for position in (0, 2):
            bad = copy.deepcopy(records)
            bad[0]['segments'][0]['action_mask'][position] = not bad[0]['segments'][0]['action_mask'][position]
            with self.assertRaises(ValueError):
                self.validate(bad)
        bad = copy.deepcopy(records)
        bad[0]['segments'][0]['input_ids'] = [1] * 32769
        bad[0]['segments'][0]['action_mask'] = [False] * 32768 + [True]
        bad[0]['segments'][0]['old_logprobs'] = [None] * 32768 + [-1.]
        bad[0]['request_token_counts'][0] = {'input_tokens': 32768, 'output_tokens': 1}
        with self.assertRaises(ValueError):
            self.validate(bad)

    def test_zero_variance_real_update_path_never_loads_or_steps(self):
        self.validate(self.records(rewards=[0] * 6))
        args = SimpleNamespace(base=learner.BASE, rollouts=self.directory / 'prepared_rollouts.json',
            provenance=self.directory / 'proof.json', output=self.directory / 'updated', resume=None,
            policy_version='base', next_policy_version='iteration-1', base_sha256='a' * 64,
            maximum_segment_tokens=32768, learning_rate=1e-5, backward_only=False, preflight=False)
        with (patch.object(learner, 'verify_preparation', return_value={}),
            patch.object(learner.factory, 'make_policy', side_effect=AssertionError('model load')) as load,
            patch.object(learner, 'require_execution_admission', side_effect=AssertionError('GPU admission')) as admission,
            patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer creation')) as optimizer,
            patch.object(torch.cuda, 'set_device', side_effect=AssertionError('CUDA device')) as cuda,
            redirect_stdout(io.StringIO()) as output):
            learner.update(args)
        event = json.loads(output.getvalue())
        self.assertEqual(event['event'], 'zero_variance_skip')
        self.assertEqual(event['optimizer_steps'], 0)
        for tool in (load, admission, optimizer, cuda):
            tool.assert_not_called()
        self.assertFalse(args.output.exists())

    def test_exact_factory25_wrapper_chain_uses_new_objective(self):
        for name in ('_inherited_update', '_bound_update', '_update', 'save_adapter', 'verify_resume'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__)

    def test_capture_conversion_preserves_errors_and_refuses_omissions(self):
        records = self.records()
        group = self.binding(records)
        before = copy.deepcopy(group)
        self.assertEqual(learner.records_from_binding(group, 'a' * 64), records)
        self.assertEqual(group, before)
        for changed in ('duplicate_seed', 'unknown_rollout', 'reward', 'missing_score'):
            bad = copy.deepcopy(group)
            if changed == 'duplicate_seed':
                bad['episodes'][1]['seed'] = bad['episodes'][0]['seed']
            elif changed == 'unknown_rollout':
                bad['all_agent_cases'][0]['rollout_index'] = 6
            elif changed == 'reward':
                bad['episodes'][0]['reward'] = 1
            else:
                bad['all_agent_cases'][0]['server_scores'] = []
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                learner.records_from_binding(bad, 'a' * 64)

    def test_prepared_probability_cannot_replace_original_behavior(self):
        records = self.records()
        self.validate(records)
        group_path = self.directory / 'binding.json'
        group_path.write_text(json.dumps(self.binding(records)))
        digest = learner.old.file_sha256
        proof = {'schema_version': 1, 'kind': 'resum_grpo_training_preparation_v1',
            'source_model_sha256': 'a' * 64, 'output_sha256': digest(self.directory / 'prepared_rollouts.json'),
            'evaluation_contract_sha256': digest(learner.EVALUATION_CONTRACT),
            'learner_compatible': True, 'bound_source_graph_verified_once': True,
            'all_six_original_attempts_still_denominator': True,
            'complete_group_binding': {'path': str(group_path), 'sha256': digest(group_path)},
            'direct_source_sha256': {str(Path(learner.__file__)): digest(Path(learner.__file__))}}
        proof_path = self.directory / 'proof.json'
        proof_path.write_text(json.dumps(proof))
        learner.verify_preparation(self.directory / 'prepared_rollouts.json', proof_path, 'a' * 64)
        records[0]['segments'][0]['old_logprobs'][-1] -= .01
        self.validate(records)
        # Updating the preparation checksum still cannot replace the bound
        # acting-policy behavior value.
        proof['output_sha256'] = digest(self.directory / 'prepared_rollouts.json')
        proof_path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, 'differ from bound captures'):
            learner.verify_preparation(self.directory / 'prepared_rollouts.json', proof_path, 'a' * 64)

    def test_strict_maximum_gate_writes_real_failed_scores(self):
        records = self.records()
        # One rare mismatch passes the mean threshold but fails the maximum.
        records[0]['segments'][0]['old_logprobs'][-1] -= .11
        rollouts = self.validate(records)
        advantages = learner.old.resum.rollout_advantages(rollouts)
        schedule = [(r, s, advantages[(r.task_id, r.rollout_id)], True) for r in rollouts for s in r.segments]
        directory = self.directory / 'audit'
        def gather(values, value):
            values[0] = value
        with (patch.object(learner, '_AUDIT_DIRECTORY', directory),
            patch.object(learner, '_ACTIVE_ADMISSION', {'source_sha256': {}, 'runtime_contract': {}}),
            patch.object(learner.dist, 'all_reduce'), patch.object(learner.dist, 'get_rank', return_value=0),
            patch.object(learner.dist, 'get_world_size', return_value=1),
            patch.object(learner.dist, 'all_gather_object', side_effect=gather), redirect_stdout(io.StringIO())):
            with self.assertRaisesRegex(RuntimeError, 'All-action policy parity failed'):
                learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        receipt = json.loads((directory / 'audit-rank0.json').read_text())
        self.assertLess(receipt['metrics']['mean_abs_error'], .02)
        self.assertGreater(receipt['metrics']['max_abs_error'], .10)
        self.assertEqual(len(receipt['raw_segments']), 18)
        self.assertFalse(receipt['metrics']['strict_actor_learner_parity_passed'])
        self.assertTrue(self.policy.training)


if __name__ == '__main__':
    unittest.main()
