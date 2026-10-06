"""Fixed new task/seeds/caps and the actual FunctionType defaults regression."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import fresh_grounded_K6_group_entry_v2 as entry
import launch_fresh_grounded_K6_parent_v2 as launcher
from test_fresh_grounded_K6_collector_v1 import fixture_binding


def prepared_call(requests, calls, events, checkpoint, *, summary_checkpoint, input_cap, output_cap,
                  context, detail_out, trajectory_messages, task_id=None, rollout_id=None):
    if task_id is not None or rollout_id is not None:
        raise AssertionError('The inherited optional defaults must remain optional')
    call = calls[0]
    return [{'input_ids': call['prompt_token_ids'] + call['completion_token_ids'],
             'resum_segment_index': 0}]


class EarlyHeadCollector(unittest.TestCase):
    def args(self):
        return argparse.Namespace(id='FRESHHEADK6REQ8ITER2', task=launcher.TASK, iteration=2,
            seed_base=launcher.SEED_BASE, parallel_attempts=2, episode_seconds=1800, model_receipt=None)

    def test_canonical_task_six_new_seeds_and_early_compaction_caps(self):
        manifest = launcher.build(self.args(), fixture_binding())
        self.assertEqual(manifest['task_number'], 8)
        self.assertEqual(manifest['instance_id'], 'requests_7505')
        self.assertEqual([row['seed'] for row in manifest['episodes']], list(range(2026100410, 2026100416)))
        self.assertFalse(set(manifest['prespecified_six_seeds']) & set(range(2026100400, 2026100406)))
        self.assertEqual((manifest['combined_context_tokens'], manifest['rendered_memory_max_tokens'],
            manifest['proposal_output_max_tokens'], manifest['safety_margin']), (32768, 8192, 2048, 256))
        self.assertEqual(manifest['retry_count'], 0)
        self.assertFalse(manifest['optimizer_admission'])
        self.assertEqual(manifest['command'][3], str(launcher.ENTRY))
        for row in manifest['episodes']:
            argv = row['argv']
            self.assertEqual(argv[argv.index('--compaction-threshold') + 1], '8192')
            self.assertEqual(argv[argv.index('--context') + 1], '32768')
            self.assertEqual(argv[argv.index('--max-steps') + 1], '60')

    def test_fixed_plan_refuses_task_seed_or_unproved_updated_alias(self):
        for name, value in [('task', 'rich_4070'), ('seed_base', 2026100400)]:
            args = self.args(); setattr(args, name, value)
            with self.assertRaises(ValueError):
                launcher.build(args, fixture_binding())
        binding = fixture_binding()
        binding['policy'] = {'version': 'iteration-1', 'alias': 'CPU-updated', 'checkpoint': 'a' * 64}
        with self.assertRaisesRegex(ValueError, 'all3PP adapter proof'):
            launcher.build(self.args(), binding)

    def test_actual_validate_clone_restores_keyword_defaults_and_8192_controls(self):
        binding = fixture_binding(); row = {'attempt_index': 0, 'seed': 2026100410, 'instance_id': 'requests_7505'}
        raw = {'status': 'complete', 'instance_id': row['instance_id'], 'model': entry.c.MODEL,
            'policy_base': entry.c.MODEL, 'policy_version': 'base', 'served_model_alias': entry.c.MODEL,
            'summary_model_alias': entry.c.MODEL, 'context_window': 32768, 'max_output_tokens_per_call': 2048,
            'max_steps': 60, 'tool_timeout_seconds': 60, 'capture_training_data': True,
            'harness': 'mini-swe-agent', 'history_mode': 'summary', 'compaction_threshold': 8192,
            'summary_max_tokens': 2048, 'server_config_sha256': '0' * 64,
            'sampling': {'temperature': 1., 'top_p': 1., 'seed': row['seed']},
            'verification': {'resolved': False}, 'snapshot_head': 'head', 'base_commit': 'base',
            'grader_version': 'version', 'grader_image_id': 'immutable-image',
            'policy_checkpoint': binding['policy']['checkpoint'], 'model_revision': 'frozen-base',
            'model_calls': 1, 'rollout_id': 'original-CPU-attempt'}
        request = json.dumps({'model': entry.c.MODEL, 'seed': row['seed'], 'max_tokens': 2048})
        response = json.dumps({'id': 'original-CPU-request', 'prompt_token_ids': [1, 2, 3],
            'choices': [{'token_ids': [7, 8], 'logprobs': {'content': [{'logprob': -.2}, {'logprob': -.3}]}}]})
        http = {'origin': 'actual_loopback_HTTP', 'http_status': 200, 'request_kind': 'agent',
            'request_body_utf8': request, 'response_body_utf8': response,
            'request_body_sha256': hashlib.sha256(request.encode()).hexdigest(),
            'response_body_sha256': hashlib.sha256(response.encode()).hexdigest(),
            'proxy_upstream_endpoint': binding['acting']['base_url']}
        call = {'training_eligible': True, 'selected_logprobs': [-.2, -.3], 'completion_token_ids': [7, 8],
            'prompt_token_ids': [1, 2, 3], 'policy_version': 'base', 'served_model': entry.c.MODEL,
            'task_id': row['instance_id'], 'rollout_id': raw['rollout_id'], 'checkpoint_id': raw['policy_checkpoint']}
        context = {'task_id': row['instance_id'], 'rollout_id': raw['rollout_id'], 'policy_base': entry.c.MODEL,
            'policy_precision': 'quantized', 'request_kind': 'agent', 'policy_version': 'base',
            'checkpoint_id': raw['policy_checkpoint']}
        def rows(path):
            return {'actual_http_calls.jsonl': [http], 'training_calls.jsonl': [call],
                    'context_requests.jsonl': [context]}.get(Path(path).name, [])
        with tempfile.TemporaryDirectory() as directory:
            with (patch.object(entry.c, 'load', side_effect=lambda path: raw if Path(path).name == 'result.json' else {}),
                  patch.object(entry.c, 'rows', side_effect=rows), patch.object(entry.c, 'sha', return_value='0' * 64),
                  patch.object(entry.c, 'native_join', return_value={'native': {'native_request_id': 'native'},
                      'native_terminal_sha256': 'a' * 64, 'all_pp': []}),
                  patch.object(entry.projection, 'validate_projection_receipts', return_value=([{}, {}], {})),
                  patch.object(entry.frozen_prepare, 'segments_from_capture', prepared_call)):
                episode = entry.validate_episode(row, Path(directory), {'binding': binding,
                    'legacy_development_exposure_preserved': False})
        self.assertEqual((episode['reward'], episode['all_agent_calls'], episode['all_agent_actions']), (0, 1, 2))
        self.assertEqual(episode['all_agent_cases'][0]['generated'], [7, 8])
        self.assertIs(entry.validate_episode.__globals__, entry.__dict__)


if __name__ == '__main__':
    unittest.main()
