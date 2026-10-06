"""Actual cap-limited call and immutable recovery controls; no service actions."""
import copy
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import live_sampler_binding_v2 as binding
import real5_complete_capture_v2 as candidate

LAB = candidate.original.LAB
RUN = LAB / 'experiments/REAL5K6CAPTUREV3/group/attempt_00_seed_2026092900'
ARTIFACT = LAB / 'experiments/QATSERVICEV92'
BASELINE = LAB / 'reports/real5_recovery_root_capture_baseline_v1.json'
BASELINE_SHA = '649ee3203d23bb26c0dd9c25caea581981870a7853da95dfcc5ce79fded60a7b'
RECEIPT = LAB / 'reports/real5_k6_episode00_completion_receipt_v2.json'
RECEIPT_SHA = '4449f2d5c3fdbbf604de7e060371d5d8ef6cca1d6f1c6a868a832bbc1fcc1b5a'


def actual_call():
    http = candidate.original.jsonl(RUN / 'actual_http_calls.jsonl')[19]
    request = json.loads(http['request_body_utf8'])
    response = json.loads(http['response_body_utf8'])
    terminal_path = next(path for path in (ARTIFACT / 'capture').glob('terminal-*.json')
                         if json.loads(path.read_text())['request_id'] == response['id'])
    terminal, _ = candidate.private_json(terminal_path)
    suffix = candidate.sha(terminal['native_request_id'].encode())[:24]
    steps = [candidate.private_json(path)[0] for path in (ARTIFACT / 'capture').glob(f'worker-*-{suffix}-*.json')]
    steps.sort(key=lambda row: row['position'])
    return dict(steps=steps, terminal=terminal, request_body=request, response=response, http_status=200)


class RecoveryControls(unittest.TestCase):
    def test_actual_length_auto_tool_mapping_preserves_records(self):
        packet = actual_call()
        before = json.dumps(packet, sort_keys=True)
        with self.assertRaisesRegex(ValueError, 'terminal reason mismatch'):
            binding.tap.bind_captured_completion(**packet)
        result = binding.bind_captured_completion(**packet)
        self.assertEqual(result['finish_reason'], 'length')
        self.assertEqual(result['http_finish_reason'], 'tool_calls')
        self.assertIsNone(result['stop_reason'])
        self.assertEqual(result['sampled_token_count'], 2048)
        self.assertFalse(result['terminal_reason_mapping']['native_stop_reclassified'])
        self.assertEqual(result['generated_token_ids'], packet['terminal']['generated_token_ids'])
        self.assertEqual(result['raw_model_logprobs'], [row['raw_model_logprob'] for row in packet['steps']])
        self.assertEqual(before, json.dumps(packet, sort_keys=True))

    def test_unproven_auto_tool_reason_and_original_identity_density_faults_fail(self):
        packet = actual_call()
        for arm in ('null_choice', 'required_choice', 'no_tools', 'empty_calls', 'short_cap',
                    'stop_reason', 'worker_id', 'score'):
            bad = copy.deepcopy(packet)
            if arm == 'null_choice': bad['request_body']['tool_choice'] = None
            if arm == 'required_choice': bad['request_body']['tool_choice'] = 'required'
            if arm == 'no_tools': bad['request_body']['tools'] = []
            if arm == 'empty_calls': bad['response']['choices'][0]['message']['tool_calls'] = []
            if arm == 'short_cap': bad['request_body']['max_tokens'] = 2047
            if arm == 'stop_reason': bad['terminal']['stop_reason'] = 50
            if arm == 'worker_id': bad['steps'][0]['native_request_id'] = 'reused-other-request'
            if arm == 'score': bad['steps'][0]['raw_model_logprob'] -= 1
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                binding.bind_captured_completion(**bad)

    def test_restore_verified_all24_and_baseline_or_service_drift_rejected(self):
        baseline = json.loads(BASELINE.read_text())
        selected = json.loads(Path(baseline['selected_snapshot_path']).read_text())['selected']
        service = SimpleNamespace(selected=selected)
        validator = candidate.AttemptValidator(artifact=ARTIFACT, service=service,
            baseline_path=BASELINE, baseline_sha256=BASELINE_SHA, recover_run_dir=RUN,
            join_output=LAB / 'reports/real5_k6_episode00_complete_capture_join_v2.json')
        receipt = validator.restore_verified_recovery(RECEIPT, RECEIPT_SHA)
        self.assertEqual(receipt['calls'], 24)
        self.assertEqual(validator.seen_native, set(baseline['baseline_native_request_ids']))
        self.assertEqual(validator.seen_files, {path.name for path in (ARTIFACT / 'capture').glob('*.json')})
        self.assertEqual(validator.seen_resident_files, {path.name for path in (ARTIFACT / 'resident').glob('*request-*.json')})
        self.assertTrue(validator.recovery_verified)
        original_sha = candidate.original.sha256
        def drift(path):
            return '0'*64 if Path(path).name.startswith('worker-') else original_sha(path)
        with patch.object(candidate.original, 'sha256', side_effect=drift), self.assertRaisesRegex(ValueError, 'baseline drift'):
            validator.check_baseline()
        service.selected = copy.deepcopy(selected)
        service.selected['unit_processes'].append({'pid': 999999, 'start_ticks': 1, 'start_time_ns': 1})
        with self.assertRaisesRegex(ValueError, 'selected service differs'):
            validator.check_baseline()
        import torch
        self.assertFalse(torch.cuda.is_initialized())


if __name__ == '__main__':
    unittest.main()
