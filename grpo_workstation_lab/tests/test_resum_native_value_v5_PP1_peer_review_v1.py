"""Independent CPU source/negative-case review; no runtime qualification."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'tests')]
import test_resum_grpo_training_native_value_v5_PP1 as author

V5 = author.learner
V4 = author.frozen
C = author.compatibility
D = author.dispatch


class IndependentReview(unittest.TestCase):
    def setUp(self):
        self.fixture = author.PP1Migration('test_namespace_and_unchanged_objective_step_restore_and_capture_controls')
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)

    def test_all_sealed_sources_and_actual_PP3_actor_manifests_unchanged(self):
        packet = LAB / 'reports/resum_grpo_training_native_value_v5_PP1_CPU_candidate.json'
        self.assertEqual(hashlib.sha256(packet.read_bytes()).hexdigest(),
                         '8d12fdbf06dce136301fb3c68e2c879bdcffc70d6ee26506195d9aec7b2a5447')
        for path in (packet, V4.SOURCE_RECORD,
                     LAB / 'reports/single5090_native_policy_v1_CPU_candidate.json',
                     LAB / 'experiments/RESUMHEADBASEBOOT3/manifest.json',
                     LAB / 'experiments/RESUMFROZENBOOT3/manifest.json'):
            row = json.loads(path.read_text())
            for relative, expected in row['source_sha256'].items():
                self.assertEqual(hashlib.sha256((LAB.parent / relative).read_bytes()).hexdigest(), expected, relative)

    def test_no_additional_contract_or_native_geometry_change_allowed(self):
        C.contract_delta(V4.CONTRACT, V5.CONTRACT)
        for key in V5.CONTRACT:
            changed = {**V5.CONTRACT, key: {'independent_review_unexpected': True}}
            with self.subTest(key=key), self.assertRaises(ValueError):
                C.contract_delta(V4.CONTRACT, changed)
        with self.assertRaises(ValueError):
            C.contract_delta(V4.CONTRACT, {**V5.CONTRACT, 'unknown_checkpoint_drift': True})
        _, proof, _ = self.fixture.proof()
        old = proof['binding']
        for schema in (True, 1.0, 2.0, '2', 0, 3):
            with self.subTest(schema=schema), self.assertRaises(ValueError):
                D.validate_binding({**old, 'schema_version': schema})
        pp1 = author.pp1_binding(old)
        for key, value in (('text_layer_range', [0, 59]), ('selected_adapter_layers', [0, 20]),
                           ('head_pp_rank', 2), ('combined_token_ceiling', 65536), ('lora_rank', 16)):
            changed = copy.deepcopy(pp1)
            changed['native_policy_geometry'][key] = value
            with self.subTest(geometry=key), self.assertRaises(ValueError):
                D.validate_binding(changed)

    def test_mean_and_max_gates_each_refuse_original_all_action_fixture(self):
        group, proof, path = self.fixture.proof()
        proof['binding'] = author.pp1_binding(proof['binding'])
        path.write_text(json.dumps(proof))
        with patch.object(author.pp1_verify, 'verify_call', side_effect=self.fixture.verified):
            V5.verify_native_values(path)
        self.assertEqual(len(V5._NATIVE_VALUES), group['total_raw_agent_calls'])
        schedule = [(rollout, segment, 0., True) for rollout in self.fixture.rollouts for segment in rollout.segments]
        baseline = copy.deepcopy(V5._NATIVE_VALUES)
        for name, values in (('mean_only', {key: [value + .02 for value in row] for key, row in baseline.items()}),
                             ('max_only', copy.deepcopy(baseline))):
            if name == 'max_only':
                values[next(iter(values))][0] += .2
            V5._NATIVE_VALUES = values
            V5._AUDIT_DIRECTORY = self.fixture.directory / name
            with self.subTest(gate=name), patch.object(V5.old.resum, 'adapter_state', side_effect=self.fixture.state), \
                    self.assertRaisesRegex(RuntimeError, 'policy parity failed'):
                V5.audit_rollout_parity(self.fixture.policy, schedule, 'cpu')
        V5._NATIVE_VALUES = baseline

    def test_V4_proof_refuses_PP1_relabel_reordered_calls_and_missing_failed_rollout(self):
        group, proof, path = self.fixture.proof()
        proof['density_basis'] = V5.HEAD_MODE
        path.write_text(json.dumps(proof))
        V4.configure_policy_factory(V5.CONTRACT['policy_factory'])
        metadata = {'contract': V4.CONTRACT, 'base_sha256': proof['base_checkpoint_sha256'],
                    'policy_version': 'iteration-1', 'applied_prepared_sha256': [proof['prepared_rollouts_sha256']],
                    'runtime_contract': {**V4.CONTRACT, 'native_current_values_path': str(path),
                        'native_current_values_sha256': V5.old.file_sha256(path),
                        'policy_version': proof['policy_version'], 'next_policy_version': 'iteration-1',
                        'prepared_sha256': proof['prepared_rollouts_sha256'],
                        'acting_calls': group['total_raw_agent_calls'], 'action_tokens': group['total_raw_agent_actions']}}
        self.assertFalse(C.original_pp3_proof(metadata)['original_PP3_proof_reinterpreted_as_PP1'])
        for mutate in ('PP1_relabel', 'reordered_calls', 'missing_R0'):
            changed = copy.deepcopy(proof)
            changed_group = copy.deepcopy(group)
            if mutate == 'PP1_relabel':
                changed['binding'] = author.pp1_binding(changed['binding'])
            elif mutate == 'reordered_calls':
                changed['cases'][0], changed['cases'][1] = changed['cases'][1], changed['cases'][0]
            else:
                failed = next(i for i, row in enumerate(changed_group['episodes']) if row['reward'] == 0)
                changed_group['episodes'].pop(failed)
            def checked(link):
                return changed if link['path'] == str(path) else changed_group
            with self.subTest(mutation=mutate), patch.object(C.source, 'checked', side_effect=checked), self.assertRaises(ValueError):
                C.original_pp3_proof(metadata)


if __name__ == '__main__':
    unittest.main()
