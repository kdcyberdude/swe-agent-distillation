"""Focused CPU checks for the real historical baseline and refusal boundaries."""
import copy
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

G = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G / 'orchestration'))
import BASE_reuse_actual_closed_baseline_v1 as reader


class HistoricalBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.verified = reader.verify_baseline()

    def test_actual_independent_baseline_and_preserved_failure(self):
        result = self.verified
        self.assertTrue(result['historical_only'])
        self.assertFalse(result['matched_pair_pass'])
        self.assertFalse(result['production_admission'])
        self.assertEqual(result['saved_baseline_owner_live_peak_bytes'], 53309960192)
        self.assertEqual(result['eventual_failed_pair_peak_bytes'], 152308576256)
        self.assertEqual(result['observed_baseline_arm_elapsed_seconds'], 7743.94272846)
        self.assertEqual({(r['worker_pid'], r['worker_start_ticks']) for rows in result['rows'].values()
            for r in rows.values()}.__len__(), 12)
        self.assertNotIn('grpo_workstation_lab/orchestration/state.json', result['source_and_raw_proofs'])
        import torch
        self.assertFalse(torch.cuda.is_initialized())
        self.assertFalse(torch.distributed.is_initialized())

    def test_original_single_arm_checks_and_failure_refuses(self):
        reader._original_single_arm_checks({'rows': self.verified['rows']})
        for path, value in [('complete_group_backward', False), ('control_deterministic_warn_only', True),
            ('selected_original_calls', 143), ('attention_backend', 'gemma_short_local_head8_attention_v1')]:
            rows = copy.deepcopy(self.verified['rows']); rows['update']['0']['backward'][path] = value
            with self.assertRaises(RuntimeError): reader._original_single_arm_checks({'rows': rows})

    def test_actual_terminal_and_timing_negative_boundaries(self):
        fixed = {key: json.loads((reader.ARTIFACT / key).read_text()) for key in reader.FIXED}
        terminal = fixed['root_actual_failed_terminal_before_p2_serving_v1.json']
        for key, value in [('all_original18_worker_epochs_gone', False), ('candidate_optimizer_steps', 1),
            ('BASE_combined_profile_qualified', True), ('original_owner', {})]:
            broken = copy.deepcopy(terminal); broken[key] = value
            with self.assertRaises(RuntimeError): reader._require_terminal(broken, self.verified['owner'], fixed['matched_cycle_failure.json'])
        failed = copy.deepcopy(fixed['matched_cycle_failure.json']); failed['actual_completed_arms'] = []
        with self.assertRaises(RuntimeError): reader._require_terminal(terminal, self.verified['owner'], failed)
        timed = fixed['baseline/arm_elapsed.json']
        for key, value in [('complete_arm_elapsed_seconds', 1), ('shared_qualification_setup_seconds', 0),
            ('end_monotonic_ns', timed['end_monotonic_ns'] + 1)]:
            broken = copy.deepcopy(timed); broken[key] = value
            with self.assertRaises(RuntimeError): reader._require_timing(broken, fixed['baseline/arm_completion_untimed.json'], self.verified['owner'])
        broken = copy.deepcopy(timed); broken['actual_memory']['peak_bytes'] = 152308576256
        with self.assertRaises(RuntimeError): reader._require_timing(broken, fixed['baseline/arm_completion_untimed.json'], self.verified['owner'])

    def test_historical_accessor_ignores_new_owner_env_and_rejects_relabel(self):
        before = os.environ.get('INVOCATION_ID')
        try:
            os.environ['INVOCATION_ID'] = 'new-candidate-owner-fixture'
            self.assertEqual(reader.historical_phase_record(self.verified, 'restore', 5), self.verified['rows']['restore']['5'])
        finally:
            if before is None: os.environ.pop('INVOCATION_ID', None)
            else: os.environ['INVOCATION_ID'] = before
        for section, key in [('owner', 'invocation_id'), ('manifest', 'id')]:
            broken = copy.deepcopy(self.verified); broken[section][key] = 'new-candidate'
            with self.assertRaises(RuntimeError): reader.historical_phase_record(broken, 'update', 0)
        broken = copy.deepcopy(self.verified)
        path = reader.BASELINE / 'update/rank_0_result.json'
        broken['source_and_raw_proofs'][str(path.relative_to(reader.R))] = '0' * 64
        with self.assertRaises(RuntimeError): reader.historical_phase_record(broken, 'update', 0)

    def test_plain_json_path_boundary_and_hash_refusal(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'fixture.json'; path.write_text('{"invalid_fixture_only":true}')
            digest = reader.stream_sha(path)
            self.assertEqual(reader._checked(str(path), digest), reader._checked(path, digest))
            with self.assertRaises(RuntimeError): reader._checked(path, '0' * 64)

    def test_actual_gradient_view_metadata_refusal(self):
        record = copy.deepcopy(self.verified['rows']['update']['0']['diagnostic_gradients'])
        record['named_local_gradients'][0]['bf16_view_is_cast'] = True
        with self.assertRaises(RuntimeError): reader._verify_gradients(record)
        record = copy.deepcopy(self.verified['rows']['update']['0']['diagnostic_gradients'])
        record['comparison_tolerance'] = .001
        with self.assertRaises(RuntimeError): reader._verify_gradients(record)


if __name__ == '__main__': unittest.main()
