"""CPU fixtures for independent values, native-valued gradients and one-step state."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v1 as learner
import test_resum_grpo_training_v1 as fixtures
from test_fresh_grounded_K6_collector_v1 import fixture_binding


def cpu_dist():
    def gather(output, value):
        output[0] = value
    return SimpleNamespace(get_world_size=lambda: 1, get_rank=lambda: 0,
        all_reduce=lambda *args, **kwargs: None, all_gather_object=gather,
        ReduceOp=SimpleNamespace(MIN='min', MAX='max', SUM='sum'), is_initialized=lambda: False)


class NativeValueTraining(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ReSumTraining()
        self.fixture.setUp()
        self.directory = self.fixture.directory
        self.policy = self.fixture.policy
        self.before = {key: getattr(learner, key) for key in ('_GROUP', '_NATIVE_VALUES', '_ADAPTER_BEFORE',
            '_ACCUMULATED', '_OPTIMIZER_STEPS', '_PREPARATION', '_ACTIVE_ADMISSION', '_AUDIT_DIRECTORY',
            'dist', 'factory', 'CONTRACT')}
        self.records = self.fixture.records()
        # The custom forward is deliberately wrong by 1.0 logprob. Native
        # values and captured behavior remain separately supplied quantities.
        for record in self.records:
            for segment in record['segments']:
                segment['old_logprobs'] = [None if value is None else value + 1 for value in segment['old_logprobs']]
        self.path = self.directory / 'prepared_rollouts.json'
        self.path.write_text(json.dumps(self.records))
        self.rollouts = learner.validate_rollouts(self.path, 'base', 'a' * 64, 32768)
        learner._NATIVE_VALUES = {(r.rollout_id, index): [segment.old_logprobs[p] + .01
            for p, active in enumerate(segment.action_mask) if active]
            for r in self.rollouts for index, segment in enumerate(r.segments)}
        learner._ACCUMULATED, learner._OPTIMIZER_STEPS = set(), 0
        learner.dist = cpu_dist()
        self.state = lambda policy: {'fixture.lora_A.weight': policy.table.detach().to(torch.bfloat16),
            'fixture.lora_B.weight': torch.zeros(32, 1, dtype=torch.bfloat16)}
        learner._ADAPTER_BEFORE = learner.adapter_checksum(self.state(self.policy))
        learner._ACTIVE_ADMISSION = {'source_sha256': {'CPU-fixture': 'a' * 64},
                                    'runtime_contract': {'policy_version': 'base'}}
        learner._AUDIT_DIRECTORY = self.directory / 'audit'

    def tearDown(self):
        for key, value in self.before.items():
            setattr(learner, key, value)
        self.fixture.tearDown()

    def test_native_value_is_independent_and_surrogate_vjp_is_explicit(self):
        current = torch.tensor([-2., -3.])
        surrogate = torch.tensor([-7., -8.], requires_grad=True)
        behavior = torch.tensor([-2.01, -3.01])
        before = behavior.clone()
        value = learner.native_surrogate_value(current, surrogate)
        self.assertTrue(torch.equal(value, current))
        self.assertFalse(torch.equal(value, behavior))
        torch.testing.assert_close(torch.autograd.grad(value.sum(), surrogate)[0], torch.ones(2))
        self.assertTrue(torch.equal(behavior, before))
        with self.assertRaisesRegex(ValueError, 'detached'):
            learner.native_surrogate_value(current.requires_grad_(), surrogate)

    def test_unequal_intervals_use_native_ratios_and_independent_analytic_gradient(self):
        advantages = learner.old.resum.rollout_advantages(self.rollouts)
        loss = sum(learner.paper_segment_loss(self.policy, r, s, advantages[(r.task_id, r.rollout_id)], 'cpu')
            for r in self.rollouts for s in r.segments)
        gradient = torch.autograd.grad(loss, self.policy.table)[0]
        expected = torch.zeros_like(self.policy.table)
        expected_loss = 0.
        for rollout in self.rollouts:
            advantage = advantages[(rollout.task_id, rollout.rollout_id)]
            for index, segment in enumerate(rollout.segments):
                denominator = learner._GROUP['denominators'][(rollout.task_id, rollout.rollout_id,
                    segment.resum_segment_index)] * learner._GROUP['interval_count']
                action_index = 0
                for position, active in enumerate(segment.action_mask):
                    if not active:
                        continue
                    native = learner._NATIVE_VALUES[(rollout.rollout_id, index)][action_index]
                    ratio = torch.exp(torch.tensor(native - segment.old_logprobs[position])).item()
                    weight = -advantage * ratio / denominator
                    expected_loss += weight
                    row_id, target = segment.input_ids[position - 1], segment.input_ids[position]
                    probabilities = self.policy.table[row_id].float().softmax(0).double().detach()
                    expected[row_id] -= weight * probabilities
                    expected[row_id, target] += weight
                    action_index += 1
        self.assertAlmostEqual(float(loss.detach()), expected_loss, places=6)
        torch.testing.assert_close(gradient, expected, rtol=1e-5, atol=1e-7)

    def test_actual_audit_gates_native_current_not_wrong_custom_forward(self):
        schedule = [(r, s, 0., True) for r in self.rollouts for s in r.segments]
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state):
            metrics = learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        self.assertTrue(metrics['strict_native_current_behavior_parity_passed'])
        self.assertAlmostEqual(metrics['max_abs_error'], .01, places=5)
        learner._NATIVE_VALUES[(self.rollouts[0].rollout_id, 0)][0] += .2
        learner._AUDIT_DIRECTORY = self.directory / 'bad-audit'
        with (patch.object(learner.old.resum, 'adapter_state', side_effect=self.state),
              self.assertRaisesRegex(RuntimeError, 'policy parity failed')):
            learner.audit_rollout_parity(self.policy, schedule, 'cpu')

    def test_complete_group_one_adamw_step_and_adapter_mutation_refusal(self):
        advantages = learner.old.resum.rollout_advantages(self.rollouts)
        optimizer = torch.optim.AdamW(self.policy.parameters(), lr=.1)
        with patch.object(learner.old.resum, '_train_collective_finite_loss',
                          side_effect=lambda loss, device: self.assertTrue(torch.isfinite(loss))):
            for r in self.rollouts:
                for segment in r.segments:
                    learner.backward_segment(self.policy, r, segment, advantages[(r.task_id, r.rollout_id)], 'cpu')
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state):
            learner.guarded_optimizer_step(self.policy, optimizer)
            self.assertEqual(learner._OPTIMIZER_STEPS, 1)
            self.assertEqual(int(optimizer.state[self.policy.table]['step']), 1)
            with self.assertRaisesRegex(RuntimeError, 'Exactly one'):
                learner.guarded_optimizer_step(self.policy, optimizer)
        learner._OPTIMIZER_STEPS = 0
        learner._ADAPTER_BEFORE = learner.adapter_checksum(self.state(self.policy))
        with torch.no_grad():
            self.policy.table.add_(.1)
        with (patch.object(learner.old.resum, 'adapter_state', side_effect=self.state),
              self.assertRaisesRegex(RuntimeError, 'unchanged current adapter')):
            learner.guarded_optimizer_step(self.policy, optimizer)
        self.assertEqual(int(optimizer.state[self.policy.table]['step']), 1)

    def test_wrapper_export_resume_and_factory_names_bind_only_successor(self):
        for name in ('_v1_update', '_inherited_update', '_bound_update', '_update', 'save_adapter',
                     'verify_resume', 'restore_resume', '_parent_admission'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
        for name in learner.POLICY_FACTORIES:
            learner.configure_policy_factory(name)
            self.assertEqual(learner.CONTRACT['kind'], 'resum_grpo_training_native_value_v1')
            self.assertEqual(learner.CONTRACT['policy_factory'], name)
            self.assertFalse(learner.CONTRACT['native_exact_backward_claim'])
        constants = learner._parent_admission.__code__.co_consts
        self.assertIn('resum_grpo_training_native_value_admissions_v1', constants)
        self.assertIn(frozenset(('tiled_cuda', 'native_current_values', 'resources')), constants)

    def test_raw_native_values_ignore_saved_arrays_and_reject_missing_call(self):
        group = self.fixture.binding(self.records)
        group_path = self.directory / 'complete_group_binding_v1.json'
        group_path.write_text(json.dumps(group))
        digest = learner.old.file_sha256
        learner._PREPARATION = {'complete_group_binding': {'path': str(group_path), 'sha256': digest(group_path)},
                               'source_model_sha256': 'a' * 64}
        proof = {'schema_version': 1, 'kind': 'resum_native_current_action_values_v1', 'status': 'complete',
            'complete_group_binding': learner._PREPARATION['complete_group_binding'],
            'prepared_rollouts_sha256': digest(self.path), 'base_checkpoint_sha256': 'a' * 64,
            'policy_version': 'base', 'policy_checkpoint': 'a' * 64, 'current_density_independently_recomputed': True,
            'original_behavior_scores_replaced': False, 'optimizer_steps_during_native_collection': 0,
            'binding': fixture_binding(), 'source_sha256': {}, 'cases': []}
        proof['binding']['policy']['checkpoint'] = 'a' * 64
        serving = learner.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py'
        proof['source_sha256'][str(serving.relative_to(learner.ROOT))] = digest(serving)
        for case in group['all_agent_cases']:
            body = learner.native.request_body(case)
            ids = body['prompt']
            scores = [None] + [-5.] * (len(ids) - 1)
            for position in case['action_positions']:
                scores[position] = case['server_scores'][position - len(case['prompt'])] + .01
            response = {'id': 'CPU-only-%d' % case['segment_index'], 'model': learner.BASE.name,
                'choices': [{'index': 0, 'prompt_token_ids': ids, 'token_ids': [7], 'finish_reason': 'length',
                    'stop_reason': None, 'prompt_logprobs': [None] + [{str(ids[p]): {'logprob': scores[p]}}
                        for p in range(1, len(ids))], 'logprobs': {'token_logprobs': scores + [-5.],
                        'tokens': ['token_id:%d' % token for token in ids + [7]]}}],
                'usage': {'prompt_tokens': len(ids), 'completion_tokens': 1, 'total_tokens': len(ids) + 1}}
            request_raw, response_raw = json.dumps(body), json.dumps(response)
            http = {'http_status': 200, 'endpoint': proof['binding']['acting']['base_url'] + '/completions',
                'request_body_utf8': request_raw, 'response_body_utf8': response_raw,
                'request_body_sha256': learner.hashlib.sha256(request_raw.encode()).hexdigest(),
                'response_body_sha256': learner.hashlib.sha256(response_raw.encode()).hexdigest()}
            path = self.directory / ('http-%d.json' % case['segment_index'])
            path.write_text(json.dumps(http))
            proof['cases'].append({'rollout_id': case['rollout_id'], 'episode_segment_index': case['episode_segment_index'],
                'actual_HTTP': {'path': str(path), 'sha256': digest(path)}, 'current_scores': [999.]})
        path = self.directory / 'native-current-values.json'
        path.write_text(json.dumps(proof))
        # Native receipts themselves have a separate all-three-PP test. Here the
        # CPU fixture isolates whether values come from raw HTTP or saved arrays.
        with patch.object(learner.capture, 'native_join', return_value={}):
            learner.verify_native_values(path)
        self.assertAlmostEqual(learner._NATIVE_VALUES[('attempt-0', 0)][0],
                               self.records[0]['segments'][0]['old_logprobs'][2] + .01)
        import native_autoregressive_trace_verify_v1 as trace
        for item in proof['cases']:
            item['density_mode'] = 'native_autoregressive_forced_decode'
        path.write_text(json.dumps(proof))
        def independently_verified(binding, case, spec):
            return {'current_native_logprobs': [score + .01 for score in case['server_scores']],
                'response_id': 'CPU-forced-only-%d' % case['segment_index'],
                'forced_sampling_logprobs_used_as_current': False,
                'original_behavior_scores_replaced': False, 'action_positions': case['action_positions']}
        with patch.object(trace, 'verify_call', side_effect=independently_verified):
            learner.verify_native_values(path)
        bad_origin = independently_verified(proof['binding'], group['all_agent_cases'][0], {})
        bad_origin['forced_sampling_logprobs_used_as_current'] = True
        with (patch.object(trace, 'verify_call', return_value=bad_origin),
              self.assertRaisesRegex(ValueError, 'raw CURRENT')):
            learner.verify_native_values(path)
        proof['cases'].pop()
        path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, 'all calls'):
            learner.verify_native_values(path)

    def test_actual_cpu_export_resume_uses_successor_contract_and_source(self):
        def adapter_policy():
            policy = torch.nn.Module()
            for name in ('q_proj', 'v_proj'):
                projection = torch.nn.Module()
                projection.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
                projection.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
                policy.add_module(name, projection)
            return policy
        policy = adapter_policy()
        optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
        sum(parameter.float().square().sum() for parameter in policy.parameters()).backward()
        optimizer.step()
        output = self.directory / 'CPU-export'
        checksum = learner.save_adapter(policy, output, learner.BASE)
        rank_states = {str(rank): learner.save_rank_state(optimizer, output, rank, 'cpu') for rank in range(6)}
        source = {'CPU-native-successor-fixture': 'd' * 64}
        source_record = self.directory / 'successor-source.json'
        source_record.write_text(json.dumps({'source_sha256': source}))
        metadata = {'contract': learner.CONTRACT, 'base_sha256': 'a' * 64,
            'policy_version': 'iteration-1', 'adapter_sha256': checksum,
            'applied_prepared_sha256': ['c' * 64], 'updates_completed': 1,
            'source_sha256': source, 'rank_state_sha256': rank_states}
        (output / 'training_state.json').write_text(json.dumps(metadata))
        with patch.object(learner, 'SOURCE_RECORD', source_record):
            self.assertEqual(learner.verify_resume(output, 'iteration-1', checksum, 'a' * 64, 'b' * 64), metadata)
            with self.assertRaisesRegex(ValueError, 'already-consumed'):
                learner.verify_resume(output, 'iteration-1', checksum, 'a' * 64, 'c' * 64)
            source_record.write_text(json.dumps({'source_sha256': {'wrong-namespace': 'e' * 64}}))
            with self.assertRaisesRegex(ValueError, 'Resume identity'):
                learner.verify_resume(output, 'iteration-1', checksum, 'a' * 64, 'b' * 64)
        restored = adapter_policy()
        restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-5)
        learner.restore_resume(restored, restored_optimizer, output, 0, 'cpu')
        for name, value in policy.state_dict().items():
            self.assertTrue(torch.equal(value, restored.state_dict()[name]))
        for original, loaded in zip(optimizer.state.values(), restored_optimizer.state.values()):
            for name, value in original.items():
                self.assertTrue(torch.equal(value, loaded[name]))
        saved_rng = torch.load(output / 'rng-rank0.pt', weights_only=True)['cpu']
        self.assertTrue(torch.equal(saved_rng, torch.get_rng_state()))

    def test_zero_variance_skips_native_replay_model_loading_and_optimizer(self):
        records = self.fixture.records(rewards=[0] * 6)
        self.path.write_text(json.dumps(records))
        args = SimpleNamespace(base=learner.BASE, rollouts=self.path, provenance=self.directory / 'proof.json',
            output=self.directory / 'updated', native_current_values=self.directory / 'not-needed-native-values.json',
            resume=None, policy_version='base', next_policy_version='iteration-1', base_sha256='a' * 64,
            maximum_segment_tokens=32768, learning_rate=1e-5, backward_only=False, preflight=False)
        with (patch.object(learner, 'verify_preparation', return_value={}),
            patch.object(learner, 'verify_native_values', side_effect=AssertionError('native replay')) as native,
            patch.object(learner.factory, 'make_policy', side_effect=AssertionError('model load')) as model,
            patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer')) as optimizer):
            learner.update(args)
        for operation in (native, model, optimizer):
            operation.assert_not_called()
        self.assertFalse(args.output.exists())


if __name__ == '__main__':
    unittest.main()
