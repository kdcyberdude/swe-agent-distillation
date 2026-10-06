"""Focused CPU checks of recovered paths, immutable actor IDs and publication."""

import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import k6_recovery_serial_input_binding_v1 as binding


class InputBindingTests(unittest.TestCase):
    def ledger(self, root):
        group = root / 'new/group'
        old = root / 'old/attempt_00_seed_2026092900'
        entries = []
        for index, seed in enumerate(binding.SEEDS):
            entries.append({'attempt_index': index, 'seed': seed, 'status': 'complete',
                'run_dir': str(old if index == 0 else group / f'attempt_{index:02d}_seed_{seed}'),
                'rollout_id': f'rollout-{index}', 'optimizer_admission': False,
                'complete_worker_native_HTTP_segment_join_verified': True,
                'docker_cleanup': {'reconciled': True}, 'service_before': {'owner': 'same'},
                'service_after': {'owner': 'same'}, 'grader_version': 'grader', 'grader_image_id': 'image'})
        return {'kind': 'real5_K6_capture_recovery_group_v1', 'status': 'complete', 'task_number': 5,
            'task': {'instance_id': 'fastapi_14301'}, 'seeds': binding.SEEDS, 'retry_limit': 0,
            'optimizer_admission': False, 'numerical_actor_qualification': False, 'attempts': entries}, group, old

    def test_complete_original_path_and_five_fresh_paths(self):
        ledger, group, old = self.ledger(Path('/CPU-fixture'))
        self.assertEqual(len(binding.validate_group_shape(ledger, group, old)), 6)
        wrong = copy.deepcopy(ledger)
        wrong['attempts'][0]['run_dir'] = str(group / 'attempt_00_seed_2026092900')
        with self.assertRaisesRegex(ValueError, 'altered original path'):
            binding.validate_group_shape(wrong, group, old)

    def test_incomplete_duplicated_or_reordered_group_is_rejected(self):
        ledger, group, old = self.ledger(Path('/CPU-fixture'))
        for alteration in ('running', 'missing', 'duplicate', 'reordered', 'actor_changed', 'grader_changed'):
            row = copy.deepcopy(ledger)
            if alteration == 'running': row['status'] = 'running'
            elif alteration == 'missing': row['attempts'].pop()
            elif alteration == 'duplicate': row['attempts'][1]['rollout_id'] = row['attempts'][0]['rollout_id']
            elif alteration == 'reordered': row['attempts'][1], row['attempts'][2] = row['attempts'][2], row['attempts'][1]
            elif alteration == 'actor_changed': row['attempts'][1]['service_after'] = {'owner': 'different'}
            elif alteration == 'grader_changed': row['attempts'][1]['grader_image_id'] = 'different'
            with self.subTest(alteration=alteration), self.assertRaises(ValueError):
                binding.validate_group_shape(row, group, old)

    def test_frozen_parser_preserves_captured_revision_and_resum_boundaries(self):
        checkpoint = 'kaggle:actual-captured-revision'
        calls, requests = [], []
        for index in range(2):
            identity = {'task_id': 'fastapi_14301', 'rollout_id': 'real-format-fixture',
                'policy_version': 'base', 'policy_base': binding.MODEL, 'policy_precision': 'quantized',
                'checkpoint_id': checkpoint, 'segment_index': index}
            calls.append({**identity, 'prompt_token_ids': [2, 5], 'completion_token_ids': [3, 3, 50],
                'selected_logprobs': [-.5, -.1, -.001], 'sampling': {'top_k': 0}})
            requests.append({**identity, 'request_kind': 'agent', 'input_token_ids': [2, 5],
                'temperature': 1., 'top_p': 1.})
        requests.insert(1, {'request_kind': 'summary', 'checkpoint_id': checkpoint,
            'task_id': 'fastapi_14301', 'rollout_id': 'real-format-fixture'})
        segments = binding.capture.segments_from_capture(requests, calls, [{'event': 'compaction'}], checkpoint,
            task_id='fastapi_14301', rollout_id='real-format-fixture', summary_checkpoint=checkpoint,
            input_cap=30720, output_cap=2048, context=32768)
        self.assertEqual([segment['resum_segment_index'] for segment in segments], [0, 1])
        self.assertEqual(segments[0]['action_mask'], [False, False, True, True, True])
        self.assertEqual(segments[0]['old_logprobs'], [None, None, -.5, -.1, -.001])
        calls[0]['checkpoint_id'] = 'other'
        with self.assertRaisesRegex(ValueError, 'policy or task'):
            binding.capture.segments_from_capture(requests, calls, [{'event': 'compaction'}], checkpoint,
                task_id='fastapi_14301', rollout_id='real-format-fixture', context=32768)

    def test_exclusive_preparation_publication_does_not_replace_input(self):
        records = [{'source': 'CPU fixture'}]
        payload = (json.dumps(records, indent=2, allow_nan=False)+'\n').encode()
        proof = {'output_sha256': hashlib.sha256(payload).hexdigest(), 'optimizer_admission': False}
        with tempfile.TemporaryDirectory() as temp:
            lab = Path(temp) / 'lab'
            output = lab / 'experiments/preparation'
            with patch.object(binding, 'LAB', lab):
                binding.write(output, records, proof)
                original = (output / 'prepared_rollouts.json').read_bytes()
                with self.assertRaises(FileExistsError):
                    binding.write(output, records, proof)
                self.assertEqual((output / 'prepared_rollouts.json').read_bytes(), original)
                self.assertFalse(json.loads((output / 'prepared_rollouts_provenance.json').read_text())['optimizer_admission'])

    def test_parser_has_no_torch_import(self):
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
