"""Bounded CPU parser checks; fixture receipts are never GPU admission."""

import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ENTRY = Path(__file__).resolve().parents[1] / 'adapters/genuine_episode_world3_replay_v1.py'
spec = importlib.util.spec_from_file_location('genuine_episode_world3_replay_v1', ENTRY)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def segment(index=0, native=None):
    generated = [3, 3, 50]  # Repeated IDs and terminal ID must remain actions.
    scores = [-.5, -.1, -.001]
    call = {'rollout_id': 'episode-1', 'task_id': 'fastapi_14301', 'request_kind': 'agent',
        'segment_index': index, 'policy_version': 'base', 'policy_base': replay.MODEL,
        'policy_precision': 'quantized', 'served_model': replay.MODEL, 'checkpoint_id': 'checkpoint-1',
        'training_eligible': True, 'prompt_token_ids': [2, 5], 'completion_token_ids': generated,
        'selected_logprobs': scores, 'sampling': {'temperature': 1., 'top_p': 1., 'top_k': 0,
            'seed': 2026092900, 'max_tokens': 2048}, 'response': {'id': f'HTTP-{index}'}}
    join = {'learning_actions': True, 'request_kind': 'agent', 'segment_index': index,
        'prompt_token_ids': call['prompt_token_ids'], 'result': {
            'status': 'complete_neutral_density', 'generated_token_ids': generated,
            'raw_model_logprobs': scores, 'sampling_logprobs': scores, 'sampled_token_count': 3,
            'terminal_token_id': 50, 'external_request_id': f'HTTP-{index}',
            'native_request_id': native or f'native-{index}', 'finish_reason': 'stop',
            'http_finish_reason': 'tool_calls', 'stop_reason': 50},
        'all_pp': [{'pp_rank': rank} for rank in range(3)],
        'worker': [{'path': 'not used in this fixture'}], 'native_terminal': {'fixture': True}}
    return call, join


class ParserTests(unittest.TestCase):
    def case(self, call, join):
        return replay.segment_case(call, join, rollout_id='episode-1', seed=2026092900,
            checkpoint='checkpoint-1', task_id='fastapi_14301')

    def test_all_sampled_ids_and_causal_positions_survive(self):
        call, join = segment()
        case = self.case(call, join)
        self.assertEqual(case['generated'], [3, 3, 50])
        self.assertEqual(case['action_positions'], [2, 3, 4])
        self.assertEqual(case['native_finish_reason'], 'stop')
        self.assertEqual(case['http_finish_reason'], 'tool_calls')

    def test_exact_32k_boundary_and_overflow(self):
        call, join = segment()
        call['prompt_token_ids'] = join['prompt_token_ids'] = [2] * 30720
        call['completion_token_ids'] = join['result']['generated_token_ids'] = [50] * 2048
        call['selected_logprobs'] = join['result']['raw_model_logprobs'] = [-.1] * 2048
        join['result']['sampling_logprobs'] = call['selected_logprobs']
        join['result']['sampled_token_count'] = 2048
        self.assertEqual(self.case(call, join)['action_positions'][-1], 32767)
        call['prompt_token_ids'] = join['prompt_token_ids'] = [2] * 30721
        with self.assertRaisesRegex(ValueError, '32k'):
            self.case(call, join)

    def test_unknown_policy_partial_density_and_transformed_sampling_fail(self):
        call, join = segment()
        for field, value in [('training_eligible', False), ('checkpoint_id', 'other'),
                             ('selected_logprobs', [float('nan')] * 3), ('prompt_token_ids', [True])]:
            broken = {**call, field: value}
            with self.assertRaises(ValueError):
                self.case(broken, join)
        broken = copy.deepcopy(join)
        broken['result']['sampling_logprobs'][1] = -.9
        with self.assertRaisesRegex(ValueError, 'join'):
            self.case(call, broken)

    def test_fixed_gate_has_no_threshold_relaxation(self):
        self.assertTrue(replay.parity_metrics([-.1], [-.1])['fixed_gate_passed'])
        self.assertFalse(replay.parity_metrics([-.101, 0., 0., 0., 0., 0.], [0.] * 6)['fixed_gate_passed'])
        self.assertFalse(replay.parity_metrics([-.021] * 20, [0.] * 20)['fixed_gate_passed'])

    def fixture(self, root):
        lab = root / 'grpo_workstation_lab'
        group = lab / 'experiments/CAPTURE/group'
        directory = group / 'attempt_00_seed_2026092900'
        directory.mkdir(parents=True)
        pins = {}

        def save(name, row, jsonl=False):
            path = directory / name
            path.write_text(('\n'.join(json.dumps(item) for item in row) if jsonl else json.dumps(row)) + '\n')
            pins[str(path.relative_to(root))] = replay.digest(path)
            return path

        receipt = {'attempt_index': 0, 'seed': 2026092900, 'run_dir': str(directory),
            'status': 'complete', 'complete_worker_native_HTTP_segment_join_verified': True,
            'optimizer_admission': False, 'docker_cleanup': {'reconciled': True},
            'service_before': {'identity': 'same'}, 'service_after': {'identity': 'same'},
            'rollout_id': 'episode-1', 'resolved': False, 'calls': 2, 'model_revision': 'checkpoint-1',
            'snapshot_head': 'prepared-head', 'grader_version': 'grader-1', 'grader_image_id': 'image-1',
            'started_at': 'start', 'finished_at': 'end'}
        config = save('server_config.json', {'fixture': 'no CUDA'})
        server_sha = replay.digest(config)
        result = {key: value for key, value in receipt.items() if key in (
            'status', 'rollout_id', 'model_revision', 'snapshot_head', 'grader_version', 'grader_image_id',
            'started_at', 'finished_at')}
        result.update(verification={'resolved': False}, context_window=32768, model_calls=2,
            capture_training_data=True, policy_checkpoint='checkpoint-1', base_commit='base',
            server_config_sha256=server_sha)
        save('result.json', result)
        calls, joins = zip(segment(0), segment(1))
        witness = save('fixture_source_link.json', {'fixture': 'CPU only'})
        link = {'path': str(witness), 'sha256': replay.digest(witness)}
        for join in joins:
            join['worker'] = [link]
            join['native_terminal'] = link
            for pair in join['all_pp']:
                pair.update(before=link, after=link)
        save('training_calls.jsonl', calls, jsonl=True)
        http = save('actual_http_calls.jsonl', [], jsonl=True)
        tokenizer = save('actual_tokenizer_calls_v2.jsonl', [], jsonl=True)
        joined = {'schema_version': 1, 'kind': 'real5_complete_capture_join_v1', 'origin': 'live_receipts',
            'status': 'pass', 'synthetic': False, 'rollout_id': 'episode-1', 'optimizer_admission': False,
            'joins': list(joins), 'actual_http_calls_sha256': replay.digest(http),
            'actual_tokenizer_calls_sha256': replay.digest(tokenizer)}
        join_path = save('complete_capture_join_v1.json', joined)
        receipt.update(complete_capture_join_path=str(join_path), complete_capture_join_sha256=replay.digest(join_path))
        ledger = {'task_number': 5, 'task': {'instance_id': 'fastapi_14301', 'base_commit': 'base'},
            'snapshot_head': 'prepared-head', 'server_config_sha256': server_sha, 'attempts': [receipt]}
        (group / 'group_real5_v1.json').write_text(json.dumps(ledger))
        parent = {'group_dir': str(group), 'task_number': 5, 'instance_id': 'fastapi_14301',
            'server_config_sha256': server_sha}
        return lab, {'run_dir': str(directory), 'completed_receipt': receipt}, parent, pins, joined, save

    def test_complete_episode_and_duplicate_or_partial_segments(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, joined, save = self.fixture(root)
            with patch.object(replay, 'ROOT', root), patch.object(replay, 'LAB', lab):
                episode = replay.complete_episode(spec, parent, pins)
                self.assertEqual(episode['reward'], 0)
                self.assertEqual(len(episode['segments']), 2)
                joined['joins'][1]['result']['native_request_id'] = 'native-0'
                join_path = save('complete_capture_join_v1.json', joined)
                spec['completed_receipt']['complete_capture_join_sha256'] = replay.digest(join_path)
                ledger_path = Path(parent['group_dir']) / 'group_real5_v1.json'
                ledger = json.loads(ledger_path.read_text())
                ledger['attempts'] = [spec['completed_receipt']]
                ledger_path.write_text(json.dumps(ledger))
                with self.assertRaisesRegex(ValueError, 'duplicate request'):
                    replay.complete_episode(spec, parent, pins)
                joined['joins'].pop()
                join_path = save('complete_capture_join_v1.json', joined)
                spec['completed_receipt']['complete_capture_join_sha256'] = replay.digest(join_path)
                ledger['attempts'] = [spec['completed_receipt']]
                ledger_path.write_text(json.dumps(ledger))
                with self.assertRaisesRegex(ValueError, 'partial'):
                    replay.complete_episode(spec, parent, pins)

    def test_incomplete_controller_receipt_rejected_before_capture_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lab, spec, parent, pins, joined, save = self.fixture(root)
            spec['completed_receipt']['status'] = 'invalid'
            ledger_path = Path(parent['group_dir']) / 'group_real5_v1.json'
            ledger = json.loads(ledger_path.read_text())
            ledger['attempts'] = [spec['completed_receipt']]
            ledger_path.write_text(json.dumps(ledger))
            with patch.object(replay, 'ROOT', root), patch.object(replay, 'LAB', lab):
                with self.assertRaisesRegex(ValueError, 'incomplete'):
                    replay.complete_episode(spec, parent, {})

    def test_parser_import_has_no_torch_or_cuda(self):
        self.assertNotIn('torch', sys.modules)


if __name__ == '__main__':
    unittest.main()
