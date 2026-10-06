"""CPU launch checks; mocked actor/owner receipts do not admit GPU work."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch

LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'orchestration'), str(LAB / 'adapters'), str(LAB / 'tests')]
import single5090_native_K6_launch_chain_gate_v1 as gate
import single5090_native_policy_actor_parent_v2 as actor
import single5090_native_policy_actor_parent_v1 as original_actor
import single5090_native_policy_export_reader_v2 as reader
import launch_fresh_grounded_K6_PP1_task5_24_parent_v1 as collector
import launch_resum_native_K6_update_parent_v3 as updater
import resume_frozen_compactor_actor_parent_v3 as frozen48
import resume_frozen_compactor_actor_parent_v2 as frozen64
import resum_grpo_training_native_value_v4 as frozen_learner
import resum_grpo_training_native_value_v5 as learner
import native_value_V4_PP1_resume_compatibility_v1 as compatibility
import single5090_native_policy_verify_v1 as pp1_verify
import prepare_native_current_head_values_v4 as producer
import check_nonzero_lora
import test_resum_grpo_training_native_value_v5_PP1 as migration_fixtures
import test_launch_resum_native_K6_update_parent_v2 as callback_fixtures
pp1_binding = migration_fixtures.pp1_binding


def adapter_policy():
    result = torch.nn.Module()
    for name in ('q_proj', 'v_proj'):
        layer = torch.nn.Module()
        layer.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
        layer.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16)
        result.add_module(name, layer)
    return result


class LaunchChain(unittest.TestCase):
    def setUp(self):
        self.fixture = migration_fixtures.PP1Migration(); self.fixture.setUp()
        self.directory = self.fixture.directory
        self.review_spec = {'path': str(gate.LEARNER_REVIEW), 'sha256': gate.LEARNER_REVIEW_SHA}
        self.review_before = updater.REVIEW, updater.REVIEW_SHA
        updater.REVIEW, updater.REVIEW_SHA = gate.LEARNER_REVIEW, gate.LEARNER_REVIEW_SHA

    def tearDown(self):
        updater.REVIEW, updater.REVIEW_SHA = self.review_before
        self.fixture.tearDown()
        self.assertFalse(torch.cuda.is_initialized())

    def args(self, iteration=2):
        return SimpleNamespace(id='FRESHHEADPP1CPUITER%d' % iteration, task='fastapi_14301', iteration=iteration,
            seed_base=2026100490 + 10 * (iteration - 2), parallel_attempts=2, episode_seconds=3000,
            model_receipt=gate.MODEL_RECEIPT, first_cycle=None, launch_review=None, learner_review=None)

    def binding(self):
        _, proof, _ = self.fixture.proof()
        binding = pp1_binding(proof['binding'])
        artifact = self.directory / 'RESUMHEADPP1CPU'
        binding['acting'].update(artifact_root=str(artifact), owner_path=str(artifact / 'parent_owned_v1.json'),
            unit='grpo-lab-resumheadpp1cpu.service')
        binding['policy'] = {'version': 'iteration-1', 'alias': 'CPU-actual-updated', 'checkpoint': 'b' * 64}
        return binding

    def export(self, module, name, base='a' * 64, runtime=None):
        module.configure_policy_factory(module.POLICY_FACTORIES[0])
        policy = adapter_policy(); optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-5)
        sum(p.float().square().sum() for p in policy.parameters()).backward(); optimizer.step()
        output = self.directory / name
        adapter_sha = module.save_adapter(policy, output, module.BASE)
        states = {str(rank): module.save_rank_state(optimizer, output, rank, 'cpu') for rank in range(6)}
        metadata = {'contract': module.CONTRACT, 'base_sha256': base, 'policy_version': 'iteration-1',
            'adapter_sha256': adapter_sha, 'rank_state_sha256': states, 'updates_completed': 1,
            'applied_prepared_sha256': [runtime['prepared_sha256'] if runtime else 'c' * 64],
            'source_sha256': json.loads(module.SOURCE_RECORD.read_text())['source_sha256'],
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required'}
        if runtime: metadata['runtime_contract'] = runtime
        (output / 'training_state.json').write_text(json.dumps(metadata))
        return output, adapter_sha, metadata

    def test_original_thirty_seeds_caps_and_one_binding_two_Docker_only(self):
        used = set(range(2026100480, 2026100486))
        for iteration in range(2, 7):
            manifest = collector.build(self.args(iteration), self.binding())
            seeds = set(manifest['prespecified_six_seeds']); self.assertFalse(used & seeds); used.update(seeds)
            self.assertEqual((manifest['task_number'], manifest['maximum_calls'], manifest['actor_binding_count']), (5, 24, 1))
            self.assertFalse(manifest['actor_pool_enabled'])
            for row in manifest['episodes']:
                argv = row['argv']
                self.assertEqual(argv[1], str(collector.RUNNER))
                for flag, value in (('--max-steps', '24'), ('--compaction-threshold', '8192'),
                    ('--context', '32768'), ('--max-output-tokens', '2048'), ('--tool-timeout-seconds', '60')):
                    self.assertEqual(argv[argv.index(flag) + 1], value)
            req = manifest['resource_request']
            self.assertEqual((req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots'], req['timeout_seconds']), (20, 6, 2, 9840))
        self.assertEqual(len(used), 36)
        for key, value in [('iteration', 1), ('seed_base', 2026100480), ('parallel_attempts', 3), ('task', 'requests_7505')]:
            args = self.args(); setattr(args, key, value)
            with self.assertRaises(ValueError): collector.build(args, self.binding())
        binding = self.binding(); binding['schema_version'] = 1
        with self.assertRaises(ValueError): collector.build(self.args(), binding)

    def test_PP1_qualification_retains_original_strict_selected_adapter_gate(self):
        binding = self.binding(); artifact = Path(binding['acting']['artifact_root']); artifact.mkdir()
        case = {'action_positions': [2], 'generated': [4]}
        case_path = self.directory / 'case.json'; http = self.directory / 'http.json'; receipt = artifact / 'actual-finish.json'
        for path, value in [(case_path, case), (http, {}), (receipt, {})]: path.write_text(json.dumps(value))
        binding['updated_policy_current_head_qualification'] = {'case': {'path': str(case_path), 'sha256': gate.proof.sha(case_path)},
            'http': {'path': str(http), 'sha256': gate.proof.sha(http)}}
        result = {'verified_policy': binding['policy'], 'current_policy_identity_verified': True,
            'density_basis': reader.adapter.BASIS, 'policy_unchanged_single_update_required': True,
            'forced_sampling_logprobs_used_as_current': False, 'original_behavior_scores_replaced': False,
            'action_positions': [2], 'current_native_logprobs': [-1.], 'allPP1_policy_receipts': [{'pp_rank': 0,
                'receipts': [{'path': str(receipt), 'sha256': gate.proof.sha(receipt)}]}],
            'strict_current_native_vs_behavior': {'strict_selected_actions_pass': True,
                'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1}}}
        with patch.object(collector.policy_verify, 'verify_call', return_value=result):
            self.assertEqual(collector.qualified_updated_call(binding, {}), result)
            result['allPP1_policy_receipts'][0]['pp_rank'] = 2
            with self.assertRaises(ValueError): collector.qualified_updated_call(binding, {})
            result['allPP1_policy_receipts'][0]['pp_rank'] = 0
            result['strict_current_native_vs_behavior']['thresholds_unchanged']['mean_abs'] = .03
            with self.assertRaises(ValueError): collector.qualified_updated_call(binding, {})

    def test_actual_tiny_V4_V5_reader_preserves_bytes_and_rejects_rank5_state(self):
        for module, name in [(frozen_learner, 'CPU-reader-V4'), (learner, 'CPU-reader-V5')]:
            output, checksum, metadata = self.export(module, name, reader.adapter.BASE_SHA)
            from safetensors import safe_open
            with safe_open(output / 'adapter_model.safetensors', framework='pt', device='cpu') as tensors:
                shapes = {key: tuple(tensors.get_tensor(key).shape) for key in tensors.keys()}
            # Tiny CPU tensor geometry is explicit; production still uses the full-model expected_shapes function.
            with patch.object(check_nonzero_lora, 'expected_shapes', return_value=shapes):
                config = reader.configure_actual_export(output, 'iteration-1', 'CPU-updated-' + name, checksum)
                identity = reader.verify_actual_export(config)
                self.assertEqual(identity['adapter_tensor_sha256'], checksum)
                self.assertFalse(identity['runtime_loaded_adapter_verified'])
                path = output / 'rng-rank5.pt'; raw = path.read_bytes(); path.write_bytes(raw + b'changed')
                with self.assertRaises(AssertionError): reader.verify_actual_export(config)
                path.write_bytes(raw)
            self.assertEqual(metadata['updates_completed'], 1)

    def test_actual_PP3_peak_changes_only_frozen_host_cap_with_margin(self):
        spec = {'path': str(frozen48.HIGHWATER_PATH), 'sha256': gate.proof.sha(frozen48.HIGHWATER_PATH)}
        frozen64.configure_namespace('RESUMFROZENCPU48', 8050); previous = frozen64.build()
        frozen48.configure_namespace('RESUMFROZENCPU48', 8050, spec); current = frozen48.build()
        self.assertEqual(previous['actor_argv'], current['actor_argv'])
        expected = dict(previous['resource_request']); expected['host_ram_peak_gib_estimate'] = 48
        self.assertEqual(expected, current['resource_request'])
        self.assertFalse(current['PP1_capacity_claim'])
        row = gate.proof.load(frozen48.HIGHWATER_PATH)
        row['MemoryCurrent_MemoryPeak_original_output'] = 'MemoryCurrent=1\nMemoryPeak=%d\n' % (40 * 2**30 + 1)
        with patch.object(gate.proof, 'checked', return_value=row):
            with self.assertRaisesRegex(AssertionError, 'plus8GiB'): frozen48.host_highwater_gate(spec, current['actor_argv'])
        self.assertEqual(3 * 48 + 48 + 3 * 8 + 4, 220)

    def test_actual_peer_review_reuse_and_false_first_cycle_refusal(self):
        self.assertEqual(gate.learner_review(self.review_spec)['status'], 'pass_CPU_source_scope_only')
        bound = updater.execution_review()
        self.assertEqual(bound['kind'], 'resum_grpo_training_native_value_v5_source_review')
        self.assertEqual(bound['reused_peer_review'], self.review_spec)
        self.assertFalse(bound['GPU_runtime_review_claim'])
        self.assertEqual(bound['source_sha256'], json.loads(gate.LEARNER_PACKET.read_text())['source_sha256'])
        with self.assertRaises(ValueError): gate.learner_review({**self.review_spec, 'sha256': '0' * 64})
        row = {'kind': 'actual_strict_native_K6_update_export_sync_resume_cycle_v1', 'status': 'pass',
            'current_boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'actual_nonzero_update_verified': True, 'all6_restore_verified': False,
            'actual_updated_native_adapter_sync_verified': True}
        with patch.object(gate.proof, 'checked', return_value=row):
            with self.assertRaisesRegex(ValueError, 'all6 resume'):
                gate.first_cycle_gate({'path': str(gate.FIRST_CYCLE), 'sha256': '0' * 64})

    def test_cpu_native_group_and_explicit_V4_resume_checked_before_launch(self):
        fixture = self.fixture; old_group, old_native, _ = fixture.proof()
        old_group_path = self.directory / 'old-PP3-group.json'; old_group_path.write_text(json.dumps(old_group))
        old_prepared_sha = gate.proof.sha(fixture.path)
        old_native['complete_group_binding'] = {'path': str(old_group_path), 'sha256': gate.proof.sha(old_group_path)}
        old_native['density_basis'] = learner.HEAD_MODE
        old_native_path = self.directory / 'old-PP3-native.json'; old_native_path.write_text(json.dumps(old_native))
        frozen_learner.configure_policy_factory(frozen_learner.POLICY_FACTORIES[0])
        runtime = {**frozen_learner.CONTRACT, 'policy_version': 'base', 'next_policy_version': 'iteration-1',
            'prepared_sha256': old_prepared_sha, 'native_current_values_path': str(old_native_path),
            'native_current_values_sha256': gate.proof.sha(old_native_path), 'acting_calls': old_group['total_raw_agent_calls'],
            'action_tokens': old_group['total_raw_agent_actions']}
        output, checksum, _ = self.export(frozen_learner, 'CPU-update-V4-resume', runtime=runtime)
        receipt = self.directory / 'CPU-explicit-V4-compatibility.json'
        receipt.write_text(json.dumps(compatibility.make_compatibility(output, gate.LEARNER_PACKET)))
        for record in fixture.records: record.update(policy_version='iteration-1', policy_checkpoint=checksum)
        fixture.path.write_text(json.dumps(fixture.records))
        group, provenance, binding_path = fixture.capture_provenance()
        group.update(policy_version='iteration-1', checkpoint_id=checksum)
        group_path = self.directory / 'complete_group_binding_v1.json'; group_path.write_text(json.dumps(group))
        proof = json.loads(provenance.read_text()); proof['complete_group_binding']['sha256'] = gate.proof.sha(group_path)
        provenance.write_text(json.dumps(proof))
        binding = pp1_binding(json.loads(binding_path.read_text()))
        binding['policy'] = {'version': 'iteration-1', 'alias': 'CPU-updated', 'checkpoint': checksum}
        binding_path.write_text(json.dumps(binding))
        with patch.object(pp1_verify, 'verify_call', side_effect=fixture.verified):
            native = producer.prepare(provenance, binding_path)
            spec = {'rollouts': str(fixture.path), 'provenance': str(provenance), 'output': str(self.directory / 'next-export'),
                'native_current_values': native['path'], 'resume': str(output), 'resume_compatibility': str(receipt),
                'policy_factory': learner.POLICY_FACTORIES[0], 'policy_version': 'iteration-1',
                'next_policy_version': 'iteration-2', 'base_sha256': 'a' * 64, 'learning_rate': 1e-5,
                'maximum_segment_tokens': 32768, 'backward_only': False, 'preflight': False}
            with patch.object(updater, 'BASE_SHA', 'a' * 64):
                ready = updater.cpu_ready(spec)
                self.assertEqual(ready['status'], 'complete_native_K6_strict_CPU_gate_pass')
                self.assertEqual(ready['runtime_contract']['resume_compatibility_sha256'], gate.proof.sha(receipt))
                with self.assertRaisesRegex(ValueError, 'explicit --resume-compatibility'):
                    updater.cpu_ready({**spec, 'resume_compatibility': None})
        self.assertFalse((self.directory / 'next-export').exists())
        args = SimpleNamespace(id='RESUMNATIVEK6UPDATECPUV3', execute=False, rollouts=fixture.path,
            provenance=provenance, native_current_values=Path(native['path']), resume=output,
            resume_compatibility=receipt, policy_version='iteration-1', next_policy_version='iteration-2')
        with patch.object(updater.subprocess, 'run', return_value=SimpleNamespace(
                returncode=0, stderr='', stdout=json.dumps(ready))):
            manifest, _ = updater._build_v3(args)
        command = manifest['command']
        self.assertEqual(command[command.index('--resume-compatibility') + 1], str(receipt))
        self.assertEqual(command[command.index('--resume') + 1], str(output))
        self.assertIn(str(updater.LEARNER), command)
        req = manifest['resource_request']
        self.assertEqual(req['physical_gpu_indices'], list(range(6)))
        self.assertEqual(req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'], 192)
        self.assertEqual((req['cpu_threads'], req['ports'], req['timeout_seconds']), (24, [29798], 10800))

    def test_V5_registry_callback_matches_actual_learner_admission_keys(self):
        original = callback_fixtures.FinalNativePrerequisite.test_actual_parent_callback_matches_unchanged_native_admission_keys
        test = FunctionType(original.__code__, {**original.__globals__,
                'parent': updater, 'learner': learner})
        with patch.object(updater, 'execute', updater._execute_v3): test(self)

    def test_PP1_actor_same_numeric_controls_and_isolated_three_namespaces(self):
        seen = set()
        for gpu in (0, 1, 5):
            ident = 'RESUMHEADPP1CPU%d' % gpu
            actor.configure_namespace(ident, 8060 + gpu, gpu)
            original_actor.configure_namespace(ident, 8060 + gpu, gpu)
            config = actor.policy_config()
            self.assertEqual(actor.actor_argv(config), original_actor.actor_argv(config))
            seen.add(str(actor.TMP))
            self.assertIs(actor.updated, reader)
            self.assertIs(actor.worker.__globals__, actor.__dict__)
            self.assertIs(updater._execute_v3.__globals__, updater.__dict__)
        self.assertEqual(len(seen), 3)
        with self.assertRaises(AssertionError): actor.configure_namespace('RESUMHEADPP1CPU2', 8062, 2)


if __name__ == '__main__': unittest.main()
