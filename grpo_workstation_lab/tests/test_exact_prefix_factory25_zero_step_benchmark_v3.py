"""CPU counter bounds, consumed-group rejection and unchanged toy objective."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

G = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(G / 'adapters'), str(G / 'tests')]
import exact_prefix_factory25_zero_step_benchmark_v3 as candidate
import resum_grpo_training_native_value_v4 as learner
import test_exact_prefix_factory25_zero_step_benchmark_v1 as existing
from test_exact_prefix_training_chain_CPU_plan_v2 import fixture


class ActualCampaignCounterChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def preparation_context(self, directory):
        records, native, denominators, intervals, _ = fixture()
        for index, record in enumerate(records):
            record.update(reward=index % 2, reward_source='synthetic',
                policy_version='native-p1', policy_checkpoint='b' * 64)
        prepared = directory / 'prepared.json'; prepared.write_text(json.dumps(records))
        provenance = directory / 'provenance.json'; provenance.write_text('{}')
        current = directory / 'native.json'; current.write_text('{}')
        rollouts = [learner.old.resum.Rollout.from_dict(record) for record in records]
        manifest = {'iteration': 2, 'partition': 'train',
            'binding': {'policy': {'version': 'native-p1', 'checkpoint': 'b' * 64}}}
        metadata = {'updates_completed': 1, 'applied_prepared_sha256': ['old-group1-only']}
        context = __import__('contextlib').ExitStack()
        context.enter_context(patch.object(learner, 'verify_preparation', return_value={
            'source_model_sha256': 'a' * 64, 'complete_group_binding': {'CPU_fixture': True}}))
        context.enter_context(patch.object(learner, 'validate_rollouts', return_value=rollouts))
        context.enter_context(patch.object(learner, 'checked_link', side_effect=lambda link:
            manifest if str(link.get('path', '')).endswith('manifest.json') else {'manifest_sha256': 'c' * 64}))
        context.enter_context(patch.object(learner, 'verify_resume', return_value=metadata))
        context.enter_context(patch.object(learner, 'verify_native_values'))
        context.enter_context(patch.object(learner, '_NATIVE_VALUES', native))
        context.enter_context(patch.object(learner, '_GROUP', {'denominators': denominators, 'interval_count': intervals}))
        return context, (prepared, provenance, current, directory / 'checkpoint1'), manifest, metadata

    def test_exact_linked_iteration2_4_6_retains_every_original_call_and_denominator(self):
        with tempfile.TemporaryDirectory() as directory:
            context, paths, manifest, metadata = self.preparation_context(Path(directory))
            with context:
                for iteration in (2, 4, 6):
                    manifest['iteration'] = iteration
                    inputs = candidate.prepare(*paths)
                    self.assertEqual(inputs['group_iteration'], iteration)
                    self.assertEqual(inputs['checkpoint_metadata']['updates_completed'], 1)
                    self.assertEqual(inputs['plan']['original_calls'], 12)
                    self.assertEqual(inputs['plan']['original_actions'], 18)
                    for chain in inputs['plan']['chains']:
                        for call in chain['call_slices']:
                            self.assertEqual(call['compaction_action_count'], 3)
                            self.assertEqual(call['compaction_count'], 6)

    def test_outside_campaign_consumed_second_update_or_changed_policy_are_refused(self):
        with tempfile.TemporaryDirectory() as directory:
            context, paths, manifest, metadata = self.preparation_context(Path(directory))
            with context:
                for iteration in (1, 7, 2.0):
                    manifest['iteration'] = iteration
                    with self.assertRaisesRegex(ValueError, 'Prespecified'): candidate.prepare(*paths)
                manifest['iteration'] = 3
                metadata['updates_completed'] = 2
                with self.assertRaisesRegex(ValueError, 'checkpoint1'): candidate.prepare(*paths)
                metadata['updates_completed'] = 1
                metadata['applied_prepared_sha256'] = [learner.old.file_sha256(paths[0])]
                with self.assertRaisesRegex(ValueError, 'unconsumed'): candidate.prepare(*paths)
                metadata['applied_prepared_sha256'] = ['old-group1-only']
                manifest['binding']['policy']['checkpoint'] = 'changed'
                with self.assertRaisesRegex(ValueError, 'exact current policy'): candidate.prepare(*paths)

    def test_actual_iteration4_whole_toy_run_reports_counter_and_never_steps(self):
        actual_run = candidate.run
        results = []
        def actual_counter_run(policy, optimizer, inputs, *args):
            result = actual_run(policy, optimizer, {**inputs, 'group_iteration': 4}, *args)
            results.append(result)
            return result
        # Existing real AdamW/causal-toy test mocks only native audit, FSDP/head
        # topology and distributed collection. Its real objective/backward runs.
        with (patch.object(existing, 'candidate', candidate),
            patch.object(candidate, 'run', side_effect=actual_counter_run)):
            existing.ExactPrefixRoundChecks().test_whole_API_never_steps_and_disarms_complete_group_barrier()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]['group_iteration'], 4)
        self.assertEqual(results[0]['optimizer_steps'], 0)
        self.assertEqual(results[0]['training_macro_rounds'], 2)
        self.assertFalse(results[0]['end_to_end_half_elapsed_verified'])
        with self.assertRaisesRegex(ValueError, 'iteration2..6'):
            candidate.run(None, None, {'group_iteration': 7}, 'cpu', Path('/unused'), {})


if __name__ == '__main__':
    unittest.main()
