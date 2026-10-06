"""Focused CPU checks for the independent head branch and zero-variance CLI."""
import json
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v2 as learner
import prepare_native_current_head_values_v1 as producer
import test_resum_grpo_training_native_value_v1 as fixtures
from test_fresh_grounded_K6_collector_v1 import fixture_binding


class IndependentHeadTraining(unittest.TestCase):
    setUp = FunctionType(fixtures.NativeValueTraining.setUp.__code__, {**fixtures.__dict__, 'learner': learner})
    tearDown = FunctionType(fixtures.NativeValueTraining.tearDown.__code__, {**fixtures.__dict__, 'learner': learner})

    def proof(self):
        group = self.fixture.binding(self.records)
        path = self.directory / 'complete_group_binding_v1.json'
        path.write_text(json.dumps(group))
        digest = learner.old.file_sha256
        learner._PREPARATION = {'complete_group_binding': {'path': str(path), 'sha256': digest(path)},
            'source_model_sha256': 'a' * 64}
        serving = learner.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/completion/serving.py'
        binding = fixture_binding()
        binding['policy']['checkpoint'] = 'a' * 64
        proof = {'schema_version': 1, 'kind': 'resum_native_current_action_values_v1', 'status': 'complete',
            'complete_group_binding': learner._PREPARATION['complete_group_binding'],
            'prepared_rollouts_sha256': digest(self.path), 'base_checkpoint_sha256': 'a' * 64,
            'policy_version': 'base', 'policy_checkpoint': 'a' * 64, 'current_density_independently_recomputed': True,
            'original_behavior_scores_replaced': False, 'optimizer_steps_during_native_collection': 0,
            'binding': binding, 'source_sha256': {str(serving.relative_to(learner.ROOT)): digest(serving)},
            'cases': [{'rollout_id': case['rollout_id'], 'episode_segment_index': case['episode_segment_index'],
                'density_mode': learner.HEAD_MODE, 'actual_HTTP': {'path': 'CPU-fixture', 'sha256': 'c' * 64},
                'current_scores': [999.]} for case in group['all_agent_cases']]}
        proof_path = self.directory / 'native-current-values.json'
        proof_path.write_text(json.dumps(proof))
        return group, proof, proof_path

    def verified(self, binding, case, http):
        return {'current_native_logprobs': [value + .01 for value in case['server_scores']],
            'response_id': 'independent-head-%d' % case['segment_index'], 'action_positions': case['action_positions'],
            'density_basis': learner.HEAD_MODE, 'policy_unchanged_single_update_required': True,
            'forced_sampling_logprobs_used_as_current': False, 'original_behavior_scores_replaced': False}

    def test_all_head_actions_feed_strict_audit_without_reading_saved_arrays(self):
        group, proof, path = self.proof()
        verifier = SimpleNamespace(verify_call=self.verified)
        with patch.dict(sys.modules, {'native_current_head_verify_v1': verifier}):
            learner.verify_native_values(path)
        self.assertEqual(len(learner._NATIVE_VALUES), len(group['all_agent_cases']))
        self.assertNotEqual(learner._NATIVE_VALUES[('attempt-0', 0)], [999.])
        schedule = [(rollout, segment, 0., True) for rollout in self.rollouts for segment in rollout.segments]
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state):
            self.assertTrue(learner.audit_rollout_parity(self.policy, schedule, 'cpu')['strict_native_current_behavior_parity_passed'])
        learner._NATIVE_VALUES[('attempt-0', 0)][0] += .2
        learner._AUDIT_DIRECTORY = self.directory / 'bad-audit'
        with (patch.object(learner.old.resum, 'adapter_state', side_effect=self.state),
              self.assertRaisesRegex(RuntimeError, 'policy parity failed')):
            learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        proof['cases'].pop()
        path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, 'all calls'):
            learner.verify_native_values(path)

    def test_typed_origin_flags_and_updated_policy_are_refused(self):
        group, proof, path = self.proof()
        for key, bad in [('density_basis', 'copied_behavior'), ('policy_unchanged_single_update_required', False),
                         ('forced_sampling_logprobs_used_as_current', True), ('original_behavior_scores_replaced', True)]:
            def bad_result(binding, case, http):
                return {**self.verified(binding, case, http), key: bad}
            with (patch.dict(sys.modules, {'native_current_head_verify_v1': SimpleNamespace(verify_call=bad_result)}),
                  self.assertRaisesRegex(ValueError, 'independent raw CURRENT')):
                learner.verify_native_values(path)
        with (patch.dict(sys.modules, {'native_current_head_verify_v1': SimpleNamespace(verify_call=self.verified)}),
              self.assertRaisesRegex(ValueError, 'adapter-byte witness')):
            learner.independent_head_values({'policy': {'version': 'iteration-1'}}, group['all_agent_cases'][0], proof['cases'][0], set())
        proof['cases'][0]['density_mode'] = 'native_completion_prompt_logprobs'
        path.write_text(json.dumps(proof))
        with self.assertRaisesRegex(ValueError, 'every original acting call'):
            learner.verify_native_values(path)

    def test_rebound_namespace_and_new_source_admission_names(self):
        for name in ('update', '_v1_update', '_inherited_update', '_bound_update', '_update', 'save_adapter',
                     'verify_resume', 'restore_resume', '_parent_admission', 'guarded_optimizer_step', '_native_head_parser_impl'):
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0])
        self.assertEqual(learner.CONTRACT['kind'], 'resum_grpo_training_native_value_v2')
        self.assertTrue(learner.CONTRACT['shared_native_backbone_claim'])
        self.assertFalse(learner.CONTRACT['independent_second_backbone_claim'])
        self.assertIn('resum_grpo_training_native_value_admissions_v2', learner._parent_admission.__code__.co_consts)
        self.assertIn('resum_grpo_training_native_value_v2_source_review', learner._parent_admission.__code__.co_consts)

    def test_zero_variance_cli_needs_no_native_file_model_or_admission(self):
        self.path.write_text(json.dumps(self.fixture.records(rewards=[0] * 6)))
        argv = ['learner', '--rollouts', str(self.path), '--provenance', str(self.directory / 'proof.json'),
            '--output', str(self.directory / 'updated'), '--policy-version', 'base',
            '--next-policy-version', 'iteration-1', '--base-sha256', 'a' * 64]
        with (patch.object(sys, 'argv', argv), patch.object(learner, 'verify_preparation', return_value={}),
              patch.object(learner, 'verify_native_values', side_effect=AssertionError('native values')) as native,
              patch.object(learner, '_parent_admission', side_effect=AssertionError('admission')) as admission,
              patch.object(learner.factory, 'make_policy', side_effect=AssertionError('model')) as model,
              patch.object(torch.optim, 'AdamW', side_effect=AssertionError('optimizer')) as optimizer):
            learner.main()
        for operation in (native, admission, model, optimizer):
            operation.assert_not_called()
        self.assertFalse((self.directory / 'updated').exists())
        with self.assertRaisesRegex(ValueError, 'nonzero-variance'):
            learner.verify_native_values(None)

    def capture_provenance(self):
        group, _, _ = self.proof()
        for episode in group['episodes']:
            stream_path = self.directory / ('original-http-%d' % episode['rollout_index']) / 'actual_http_calls.jsonl'
            stream_path.parent.mkdir()
            rows = []
            for case in group['all_agent_cases']:
                if case['rollout_id'] != episode['rollout_id']:
                    continue
                request = json.dumps({'model': learner.BASE.name, 'seed': case['seed']})
                response = json.dumps({'id': 'independent-head-%d' % case['segment_index'],
                    'prompt_token_ids': case['prompt'], 'choices': [{'token_ids': case['generated']}]})
                request_sha = learner.hashlib.sha256(request.encode()).hexdigest()
                response_sha = learner.hashlib.sha256(response.encode()).hexdigest()
                case['native_join'] = {'raw_request_sha256': request_sha, 'raw_response_sha256': response_sha}
                rows.append({'request_kind': 'agent', 'origin': 'actual_loopback_HTTP', 'http_status': 200,
                    'proxy_upstream_endpoint': fixture_binding()['acting']['base_url'],
                    'request_body_utf8': request, 'request_body_sha256': request_sha,
                    'response_body_utf8': response, 'response_body_sha256': response_sha})
            stream_path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
            episode['raw_source_sha256'] = {str(stream_path): learner.old.file_sha256(stream_path)}
        group_path = self.directory / 'complete_group_binding_v1.json'
        group_path.write_text(json.dumps(group))
        proof = {'schema_version': 1, 'kind': 'resum_grpo_training_preparation_v1',
            'source_model_sha256': 'a' * 64, 'output_sha256': learner.old.file_sha256(self.path),
            'evaluation_contract_sha256': learner.old.file_sha256(learner.EVALUATION_CONTRACT),
            'learner_compatible': True, 'bound_source_graph_verified_once': True,
            'all_six_original_attempts_still_denominator': True,
            'complete_group_binding': {'path': str(group_path), 'sha256': learner.old.file_sha256(group_path)},
            'direct_source_sha256': {path: sha for episode in group['episodes'] for path, sha in episode['raw_source_sha256'].items()}}
        provenance = self.directory / 'preparation_proof.json'
        provenance.write_text(json.dumps(proof))
        binding_path = self.directory / 'actual-binding.json'
        binding = fixture_binding()
        binding['policy']['checkpoint'] = 'a' * 64
        binding_path.write_text(json.dumps(binding))
        return group, provenance, binding_path

    def test_producer_binds_every_original_HTTP_body_without_replay(self):
        group, provenance, binding_path = self.capture_provenance()
        with patch.dict(sys.modules, {'native_current_head_verify_v1': SimpleNamespace(verify_call=self.verified)}):
            result = producer.prepare(provenance, binding_path)
        artifact = json.loads(Path(result['path']).read_text())
        self.assertEqual(len(artifact['cases']), group['total_raw_agent_calls'])
        self.assertEqual(result['original_actions'], group['total_raw_agent_actions'])
        self.assertFalse(artifact['independent_second_backbone_claim'])
        self.assertFalse(result['optimizer_admission'])
        for case, item in zip(group['all_agent_cases'], artifact['cases']):
            http = learner.checked_link(item['actual_HTTP'])
            self.assertEqual(http['request_body_sha256'], case['native_join']['raw_request_sha256'])
            self.assertEqual(http['response_body_sha256'], case['native_join']['raw_response_sha256'])
            self.assertEqual(http['endpoint'], fixture_binding()['acting']['base_url'] + '/chat/completions')
            self.assertEqual(http['original_HTTP_stream']['sha256'], learner.old.file_sha256(Path(http['original_HTTP_stream']['path'])))

    def test_zero_variance_producer_reads_no_binding_or_native_receipts(self):
        self.records = self.fixture.records(rewards=[0] * 6)
        self.path.write_text(json.dumps(self.records))
        group, provenance, binding_path = self.capture_provenance()
        binding_path.unlink()
        with (patch.object(learner.capture, 'validate_binding', side_effect=AssertionError('native binding')) as binding,
              patch.object(learner, 'verify_native_values', side_effect=AssertionError('native receipts')) as native):
            result = producer.prepare(provenance, binding_path)
        self.assertEqual(result['status'], 'zero_variance_skip')
        self.assertFalse(result['native_current_artifact_created'])
        binding.assert_not_called()
        native.assert_not_called()
        self.assertFalse((self.directory / 'native_current_head_values_v1').exists())


if __name__ == '__main__':
    unittest.main()
