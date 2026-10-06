"""Effective inherited native call guard under the new TEST role; CPU fixtures only."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import paired_internal_TEST84_entry_v1 as entry


class Checks(unittest.TestCase):
    def test_actual_transitive_validate_keeps_native_identity_and_both_thresholds(self):
        binding = {'policy': {'version': 'native-p6', 'checkpoint': 'CPU-immutable'}}
        row = {'arm': entry.v.ARMS[1], 'task_number': 84, 'instance_id': 'fastapi_14978'}
        raw = {'grader_version': entry.v.load(entry.v.PLAN)['grader_version'],
            'all_agent_cases': [{'episode_segment_index': 0, 'native_join': {
                'raw_request_sha256': 'a' * 64, 'raw_response_sha256': 'b' * 64}}],
            'all_agent_calls': 1, 'all_agent_actions': 2}
        http = {'request_kind': 'agent', 'request_body_sha256': 'a' * 64,
            'response_body_sha256': 'b' * 64, 'proxy_upstream_endpoint': 'CPU-no-HTTP'}
        verified = {'verified_policy': binding['policy'], 'current_policy_identity_verified': True,
            'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True,
                'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}}
        saved = []
        with patch.object(entry.source, 'validate_episode', return_value=raw), \
                patch.object(entry.c, 'rows', return_value=[http]), \
                patch.object(entry.c, 'verify_call', return_value=verified) as verify, \
                patch.object(entry.c, 'sha', return_value='c' * 64), \
                patch.object(entry.parent.p, 'create', side_effect=lambda path, value: saved.append((path, value))), \
                patch.object(Path, 'mkdir'):
            result = entry.validate_episode(row, LAB / 'experiments/CPU-unused-TEST84', {'binding': binding})
            self.assertTrue(result['test_only']); self.assertFalse(result['validation_only'])
            self.assertEqual(verify.call_args.args[0], binding)
            self.assertEqual(saved[-1][1]['all_original_actions'], 2)
            for bad in ({**verified, 'current_policy_identity_verified': False},
                    {**verified, 'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True,
                        'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .2}}}):
                verify.return_value = bad
                with self.assertRaises(ValueError):
                    entry.validate_episode(row, LAB / 'experiments/CPU-unused-TEST84', {'binding': binding})
        if 'torch' in sys.modules:
            self.assertFalse(sys.modules['torch'].cuda.is_initialized())


if __name__ == '__main__': unittest.main()
