"""CPU source checks; mocked actor proofs never qualify runtime capacity or policy."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import threading
from types import FunctionType, SimpleNamespace
import unittest
from unittest.mock import patch

import torch
LAB = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration'), str(LAB / 'tests')]
import resum_grpo_training_native_value_v6 as learner
import resum_grpo_training_native_value_v5 as single
import resum_grpo_training_native_value_v4 as original
import prepare_native_current_head_values_v5 as producer
import PP1_three_actor_binding_v1 as multi
import native_value_PP1_multi_resume_compatibility_v1 as compatibility
import single5090_native_policy_verify_v1 as pp1
import fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v1 as entry
import fresh_grounded_K6_capture_PP1_three_actor_v1 as capture
import launch_fresh_grounded_K6_PP1_three_actor_task5_24_parent_v1 as collector
import launch_resum_native_K6_update_parent_v4 as update
import single5090_native_policy_actor_parent_v3 as actor_parent
import launch_PP1_three_actor_parallel_support_v1 as parallel
import lease_run_PP1_three_actor_v1 as lease
import PP1_three_actor_K6_gate_v1 as gate
import test_resum_grpo_training_native_value_v2 as prior
import test_resum_grpo_training_native_value_v5_PP1 as prior_PP1


def rebind(function):
    return FunctionType(function.__code__, {**function.__globals__, 'learner': learner})


def fixture_bundle(binding=None):
    binding = copy.deepcopy(binding or prior.fixture_binding())
    binding['policy'] = {'version': 'native-p1', 'alias': 'CPU-three-owner-updated', 'checkpoint': 'b' * 64}
    binding['summary']['original_service_owner'] = {'unit': binding['summary']['unit'], 'main_pid': 90,
        'main_start_ticks': 1, 'invocation_id': 'CPU-summary-epoch', 'control_group': '/CPU-summary-only'}
    actors = []
    for index in range(3):
        row = prior_PP1.pp1_binding(copy.deepcopy(binding))
        root = LAB / 'experiments' / ('RESUMHEADPP1CPU%d' % index)
        row['acting'].update(artifact_root=str(root), owner_path=str(root / 'parent_owned_v1.json'),
            unit='grpo-lab-resumheadpp1cpu%d.service' % index, base_url='http://127.0.0.1:%d/v1' % (8230 + index))
        row['acting']['workers'][0]['pid'] = 100 + index
        row['acting']['original_service_owner'] = {'unit': row['acting']['unit'], 'main_pid': 200 + index,
            'main_start_ticks': 1, 'invocation_id': 'CPU-actor-epoch-%d' % index, 'control_group': '/CPU-actor-only-%d' % index}
        actors.append(row)
    return {'schema_version': 3, 'kind': multi.KIND, 'root_authorized_once': True,
        'attempt_actor_indices': list(multi.ASSIGNMENT), 'actors': actors}


class ThreeActorCPU(unittest.TestCase):
    _set_up = rebind(prior.IndependentHeadTraining.setUp)
    _tear_down = rebind(prior.IndependentHeadTraining.tearDown)
    proof = rebind(prior.IndependentHeadTraining.proof)
    capture_provenance = rebind(prior.IndependentHeadTraining.capture_provenance)
    test_unchanged_analytic_loss_and_unequal_interval_gradient = rebind(
        prior.fixtures.NativeValueTraining.test_unequal_intervals_use_native_ratios_and_independent_analytic_gradient)
    test_original_complete_K6_exactly_one_real_AdamW_step = rebind(
        prior.fixtures.NativeValueTraining.test_complete_group_one_adamw_step_and_adapter_mutation_refusal)

    def setUp(self):
        temporary = tempfile.TemporaryDirectory
        with patch.object(tempfile, 'TemporaryDirectory', side_effect=lambda **kw:
                temporary(dir=LAB / 'experiments', prefix='CPU_PP1_THREE_', **kw)): self._set_up()
        self.resume_before = learner._RESUME_COMPATIBILITY
        self.native_before = getattr(learner, '_PREPARATION_NATIVE', None)
        self.original_contract, self.single_contract = dict(original.CONTRACT), dict(single.CONTRACT)
        learner.configure_policy_factory(learner.POLICY_FACTORIES[0]); learner._RESUME_COMPATIBILITY = None

    def tearDown(self):
        learner._RESUME_COMPATIBILITY = self.resume_before
        if self.native_before is None: learner.__dict__.pop('_PREPARATION_NATIVE', None)
        else: learner._PREPARATION_NATIVE = self.native_before
        original.configure_policy_factory(self.original_contract['policy_factory'])
        single.configure_policy_factory(self.single_contract['policy_factory'])
        self._tear_down(); self.assertFalse(torch.cuda.is_initialized())

    def updated(self):
        for row in self.records: row.update(policy_version='native-p1', policy_checkpoint='b' * 64)
        self.path.write_text(json.dumps(self.records))
        self.rollouts = learner.validate_rollouts(self.path, 'native-p1', 'a' * 64, 32768)

    def group_owners(self, group, bundle):
        group.update(policy_version='native-p1', checkpoint_id='b' * 64, actor_binding_bundle=bundle)
        for row in group['episodes'] + group['all_agent_cases']:
            index = row['rollout_index']; binding = multi.attempt_binding(bundle, index)
            row.update(acting_actor_index=multi.ASSIGNMENT[index], acting_binding_sha256=multi.binding_sha(binding))
        return group

    def multi_proof(self):
        self.updated(); group, proof, path = self.proof(); bundle = fixture_bundle(proof.pop('binding'))
        self.group_owners(group, bundle)
        group_path = self.directory / 'complete_group_binding_v1.json'; group_path.write_text(json.dumps(group))
        learner._PREPARATION['complete_group_binding']['sha256'] = learner.old.file_sha256(group_path)
        proof.update(schema_version=2, kind='resum_multi_actor_native_current_action_values_v1',
            actor_binding_bundle=bundle, policy_version='native-p1', policy_checkpoint='b' * 64)
        for item, case in zip(proof['cases'], group['all_agent_cases']):
            for key in ('acting_actor_index', 'acting_binding_sha256'): item[key] = case[key]
        path.write_text(json.dumps(proof)); return group, proof, path

    def verified(self, binding, case, http):
        return {**prior.IndependentHeadTraining.verified(self, binding, case, http),
            'verified_policy': dict(binding['policy']), 'current_policy_identity_verified': True}

    def test_bundle_rejects_owner_epoch_policy_and_assignment_substitution(self):
        good = fixture_bundle(); self.assertIs(multi.validate_bundle(good), good)
        for mutate in (lambda b: b['attempt_actor_indices'].reverse(),
                lambda b: b['actors'][1]['policy'].update(checkpoint='c' * 64),
                lambda b: b['actors'][1]['acting'].update(base_url=b['actors'][0]['acting']['base_url']),
                lambda b: b['actors'][1]['acting']['original_service_owner'].update(invocation_id='CPU-actor-epoch-0'),
                lambda b: b['actors'][2].update(schema_version=1)):
            bad = copy.deepcopy(good); mutate(bad)
            with self.assertRaises(ValueError): multi.validate_bundle(bad)
        with self.assertRaises(ValueError): multi.attempt_binding(good, True)

    def test_every_action_selects_original_owner_and_strict_audit_rejects_changes(self):
        group, proof, path = self.multi_proof(); selected = []
        def verify(binding, case, http):
            self.assertEqual(binding, proof['actor_binding_bundle']['actors'][multi.ASSIGNMENT[case['rollout_index']]])
            selected.append(case['rollout_index']); return self.verified(binding, case, http)
        with patch.object(pp1, 'verify_call', side_effect=verify): learner.verify_native_values(path)
        self.assertEqual(len(selected), group['total_raw_agent_calls'])
        self.assertEqual(sum(map(len, learner._NATIVE_VALUES.values())), group['total_raw_agent_actions'])
        schedule = [(r, s, 0., True) for r in self.rollouts for s in r.segments]
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state):
            self.assertTrue(learner.audit_rollout_parity(self.policy, schedule, 'cpu')['strict_native_current_behavior_parity_passed'])
        learner._NATIVE_VALUES[('attempt-0', 0)][0] += .2; learner._AUDIT_DIRECTORY = self.directory / 'bad-audit'
        with patch.object(learner.old.resum, 'adapter_state', side_effect=self.state), self.assertRaisesRegex(RuntimeError, 'policy parity failed'):
            learner.audit_rollout_parity(self.policy, schedule, 'cpu')
        for mutate in (lambda p: p['cases'][0].update(acting_actor_index=1), lambda p: p['cases'].pop(),
                lambda p: p.update(schema_version=1), lambda p: p['actor_binding_bundle']['actors'][0]['acting']['original_service_owner'].update(invocation_id='changed')):
            bad = copy.deepcopy(proof); mutate(bad); path.write_text(json.dumps(bad))
            with patch.object(pp1, 'verify_call', side_effect=self.verified), self.assertRaises(ValueError): learner.verify_native_values(path)
        path.write_text(json.dumps(proof))
        with patch.object(pp1, 'verify_call', side_effect=lambda *args: {**self.verified(*args), 'response_id': 'reused'}), self.assertRaises(ValueError):
            learner.verify_native_values(path)

    def test_producer_preserves_original_HTTP_and_single_owner_consumer_refuses(self):
        self.updated(); group, provenance, binding_path = self.capture_provenance(); bundle = fixture_bundle()
        self.group_owners(group, bundle)
        for episode in group['episodes']:
            stream = Path(next(iter(episode['raw_source_sha256'])))
            rows = [json.loads(line) for line in stream.read_text().splitlines()]
            for row in rows: row['proxy_upstream_endpoint'] = multi.attempt_binding(bundle, episode['rollout_index'])['acting']['base_url']
            stream.write_text(''.join(json.dumps(row) + '\n' for row in rows)); episode['raw_source_sha256'][str(stream)] = learner.old.file_sha256(stream)
        group_path = self.directory / 'complete_group_binding_v1.json'; group_path.write_text(json.dumps(group))
        prep = json.loads(provenance.read_text()); prep['complete_group_binding']['sha256'] = learner.old.file_sha256(group_path)
        prep['direct_source_sha256'] = {p: s for e in group['episodes'] for p, s in e['raw_source_sha256'].items()}
        provenance.write_text(json.dumps(prep)); binding_path.write_text(json.dumps(bundle))
        with patch.object(pp1, 'verify_call', side_effect=self.verified): result = producer.prepare(provenance, binding_path)
        artifact_path = Path(result['path']); artifact = json.loads(artifact_path.read_text())
        self.assertNotIn('binding', artifact); self.assertEqual(artifact['actor_binding_bundle'], bundle)
        self.assertEqual(len(artifact['cases']), group['total_raw_agent_calls'])
        self.assertEqual(result['original_actions'], group['total_raw_agent_actions'])
        for case, item in zip(group['all_agent_cases'], artifact['cases']):
            http = learner.checked_link(item['actual_HTTP']); binding = multi.case_binding(group, bundle, case, item)
            self.assertEqual(http['endpoint'], binding['acting']['base_url'] + '/chat/completions')
            self.assertEqual(http['request_body_sha256'], case['native_join']['raw_request_sha256'])
            self.assertEqual(http['response_body_sha256'], case['native_join']['raw_response_sha256'])
            self.assertEqual(http['original_HTTP_stream']['sha256'], learner.old.file_sha256(Path(http['original_HTTP_stream']['path'])))
        with patch.object(single, '_GROUP', learner._GROUP), patch.object(single, '_PREPARATION', learner._PREPARATION), self.assertRaises(ValueError):
            single.verify_native_values(artifact_path)

    def test_fixed_queues_use_three_workers_and_one_inflight_attempt_per_actor(self):
        barrier, lock = threading.Barrier(3), threading.Lock(); active = [0, 0, 0]; maxima = [0, 0, 0]; started = []
        manifest = {'actor_binding_bundle': fixture_bundle(), 'parallel_attempts': 3,
            'episodes': [{'attempt_index': i} for i in range(6)]}
        def attempt(row, manifest, deadline):
            index = row['attempt_index']; actor = multi.ASSIGNMENT[index]
            with lock:
                active[actor] += 1; maxima[actor] = max(maxima[actor], active[actor]); started.append(index)
            if index < 3: barrier.wait(timeout=3)
            with lock: active[actor] -= 1
            return {'rollout_index': index, 'status': 'complete'}
        with patch.object(entry, 'run_attempt', side_effect=attempt): results = entry.run_queues(manifest, 0)
        self.assertEqual([r['rollout_index'] for r in results], list(range(6)))
        self.assertEqual(maxima, [1, 1, 1]); self.assertEqual(sorted(started[:3]), [0, 1, 2])

    def test_source_namespaces_core_code_and_all_original_numeric_controls(self):
        compatibility.contract_delta(original.CONTRACT, learner.CONTRACT); compatibility.contract_delta(single.CONTRACT, learner.CONTRACT)
        for name in ('paper_segment_loss', 'native_surrogate_value', 'backward_segment', 'guarded_optimizer_step',
                'save_adapter', 'restore_resume', '_update', 'audit_rollout_parity', 'independent_head_values', 'update'):
            self.assertEqual(getattr(learner, name).__code__, getattr(single, name).__code__, name)
            self.assertIs(getattr(learner, name).__globals__, learner.__dict__, name)
        self.assertIs(producer.learner, learner); self.assertIs(producer.prepare.__globals__, producer.__dict__)
        self.assertIs(capture.common, learner.capture); self.assertIs(entry.c, learner.capture)
        self.assertIs(parallel.parent.lease, lease); self.assertIs(parallel.launch.__globals__, parallel.__dict__)
        self.assertIs(parallel.parent.launch_owned.__globals__, parallel.parent.__dict__)
        self.assertIn('orchestration/lease_run_PP1_three_actor_v1.py', parallel.parent.launch_owned.__code__.co_consts)
        self.assertIn('resum_grpo_training_native_value_admissions_v6', learner._parent_admission.__code__.co_consts)
        self.assertIn('resum_grpo_training_native_value_v6_source_review', learner._parent_admission.__code__.co_consts)
        self.assertEqual(update.REGISTRY, learner.ADMISSIONS)
        self.assertIs(actor_parent.worker.__globals__, actor_parent.__dict__)
        self.assertIs(actor_parent._actor_worker.__globals__, actor_parent.__dict__)
        self.assertIs(actor_parent.build.__globals__, actor_parent.__dict__)
        self.assertEqual(actor_parent.PACKET, learner.SOURCE_RECORD)
        self.assertIn(11, actor_parent._actor_worker.__code__.co_consts)
        args = SimpleNamespace(id='CPU3ACTORK6', iteration=2, task='fastapi_14301', seed_base=2026100490,
            parallel_attempts=3, episode_seconds=3000, model_receipt=gate.MODEL_RECEIPT,
            first_cycle=None, launch_review=None, learner_review=None, single_launch_review=None)
        bundle = fixture_bundle(); manifest = collector.build(args, bundle)
        self.assertNotIn('binding', manifest); self.assertEqual(manifest['actor_queues'], [[0, 3], [1, 4], [2, 5]])
        self.assertEqual((manifest['resource_request']['host_ram_peak_gib_estimate'], manifest['resource_request']['cpu_threads'],
            manifest['resource_request']['docker_slots'], manifest['resource_request']['timeout_seconds']), (28, 8, 3, 9840))
        for row in manifest['episodes']:
            binding = multi.attempt_binding(bundle, row['attempt_index']); argv = row['argv']
            self.assertEqual(row['acting_binding_sha256'], multi.binding_sha(binding))
            for flag, expected in (('--max-steps', '24'), ('--compaction-threshold', '8192'), ('--context', '32768'),
                    ('--max-output-tokens', '2048'), ('--summary-max-tokens', '2048'), ('--temperature', '1'), ('--top-p', '1'),
                    ('--base-url', binding['acting']['base_url']), ('--policy-checkpoint', 'b' * 64)):
                self.assertEqual(argv[argv.index(flag) + 1], expected)

    def test_capacity_unknown_or_unmeasured48_and_unqualified_three_slots_refused(self):
        bundle = fixture_bundle()
        with self.assertRaises(FileNotFoundError): gate.actual_capacity_bundle(bundle)
        manifest = {'actor_manifest_kind': 'single5090_native_current_head_actor_v1', 'host_RAM48_actual_highwater_required': False,
            'resource_request': {'physical_gpu_indices': [0], 'host_ram_peak_gib_estimate': 64, 'host_ram_reserve_gib': 0, 'cpu_threads': 8}}
        with patch.object(gate.proof, 'load', return_value=manifest), self.assertRaisesRegex(ValueError, 'actual capacity'):
            gate.actual_capacity_bundle(bundle)
        with self.assertRaises((KeyError, ValueError)): lease.three_slot_admission({'kind': 'old_single_owner_parent'})
        self.assertEqual(3 * 48 + 48 + 4 + 3 * 8, 220); self.assertLessEqual(220, 224)
        self.assertEqual(3 * 8 + 8 + 2 + 3 * 2, 40); self.assertLessEqual(40, 48)

    def test_effective_CPU_parent_requires_all_actions_and_explicit_resume(self):
        group, proof, path = self.multi_proof()
        compatibility_path = self.directory / 'explicit-CPU-source-compatibility.json'
        compatibility_path.write_text('{}')
        spec = {'rollouts': str(self.path), 'provenance': str(self.directory / 'CPU-preparation.json'),
            'output': str(self.directory / 'updated'), 'native_current_values': str(path),
            'resume': str(self.directory / 'previous-export'), 'resume_compatibility': str(compatibility_path),
            'base_sha256': 'a' * 64, 'policy_version': 'native-p1', 'next_policy_version': 'native-p2',
            'policy_factory': learner.POLICY_FACTORIES[0], 'learning_rate': 1e-5,
            'maximum_segment_tokens': 32768, 'backward_only': False, 'preflight': False}
        preparation = learner._PREPARATION
        Path(spec['provenance']).write_text(json.dumps(preparation))
        source_record = self.directory / 'CPU-parent-source-record.json'; source_record.write_text('{}')
        previous = Path(spec['resume']); previous.mkdir(); (previous / 'training_state.json').write_text('{}')
        def restored(directory, version, checkpoint, base, fresh):
            self.assertEqual(directory, Path(spec['resume']))
            self.assertEqual((version, checkpoint, base, fresh), ('native-p1', 'b' * 64, 'a' * 64, learner.old.file_sha256(self.path)))
            self.assertEqual(learner._RESUME_COMPATIBILITY, compatibility_path)
        with patch.object(update, 'BASE_SHA', 'a' * 64), patch.object(update, 'PACKET', source_record), patch.object(learner, 'verify_preparation', return_value=preparation), \
                patch.object(learner, 'verify_resume', side_effect=restored) as resume, \
                patch.object(pp1, 'verify_call', side_effect=self.verified):
            ready = update.cpu_ready(spec)
            self.assertEqual(ready['status'], 'complete_native_K6_strict_CPU_gate_pass')
            self.assertEqual((ready['gate']['calls'], ready['gate']['actions']), (group['total_raw_agent_calls'], group['total_raw_agent_actions']))
            self.assertEqual(ready['gate']['thresholds'], {'mean_abs': .02, 'max_abs': .1})
            self.assertEqual(ready['runtime_contract']['acting_actor_count'], 3)
            self.assertEqual(ready['runtime_contract']['kind'], learner.CONTRACT['kind'])
            resume.assert_called_once()
            bad = {**spec, 'resume': None}
            with self.assertRaisesRegex(ValueError, 'actual previous published'): update.cpu_ready(bad)
        def drift(*args):
            result = self.verified(*args); result['current_native_logprobs'][0] += .2; return result
        with patch.object(update, 'BASE_SHA', 'a' * 64), patch.object(update, 'PACKET', source_record), patch.object(learner, 'verify_preparation', return_value=preparation), \
                patch.object(learner, 'verify_resume', side_effect=restored), patch.object(pp1, 'verify_call', side_effect=drift), \
                self.assertRaisesRegex(RuntimeError, 'CURRENT/behavior gate failed'):
            update.cpu_ready(spec)

    def test_three_slot_cap_is_source_guarded_before_runtime_and_original_caps_stay_two(self):
        req = {'docker_slots': 3, 'host_ram_peak_gib_estimate': 28, 'cpu_threads': 8,
            'physical_gpu_indices': [], 'host_ram_reserve_gib': 0}
        manifest = {'kind': 'fresh_grounded_PP1_three_actor_K6_parent_v1', 'parallel_attempts': 3,
            'resource_request': req, 'actor_binding_bundle': fixture_bundle(), 'independent_launch_review': {'CPU-only': True},
            'source_sha256': {'CPU-reviewed-source': 'a' * 64}}
        packet = {'source_sha256': manifest['source_sha256']}
        with patch.object(gate, 'launch_review', side_effect=ValueError('CPU missing independent review')), \
                patch.object(gate, 'actual_capacity_bundle', side_effect=AssertionError('capacity must follow review')), \
                self.assertRaisesRegex(ValueError, 'independent review'):
            lease.three_slot_admission(manifest)
        with patch.object(gate, 'launch_review', return_value={}), \
                patch.object(gate, 'actual_capacity_bundle', side_effect=ValueError('CPU unmeasured capacity')), \
                self.assertRaisesRegex(ValueError, 'unmeasured capacity'):
            lease.three_slot_admission(manifest)
        with patch.object(gate, 'launch_review', return_value={}), patch.object(gate, 'actual_capacity_bundle', return_value={}), \
                patch.object(gate.proof, 'load', return_value=packet):
            lease.three_slot_admission(manifest)
            bad = copy.deepcopy(manifest); bad['source_sha256'] = {}
            with self.assertRaisesRegex(ValueError, 'reviewed three-slot source'): lease.three_slot_admission(bad)
        import lease_run_parallel_v1 as original_lease
        import launch_postupdate27_parallel_parent_v1 as original_parallel
        self.assertIn('Parallel task Docker concurrency is capped at two', original_lease.launch.__code__.co_consts)
        self.assertIn('Two Docker slots maximum', original_parallel.resource_preflight.__code__.co_consts)
        self.assertEqual(lease.STATE, original_lease.STATE); self.assertEqual(lease.LOCK, original_lease.LOCK)

    def test_original_V4_and_V5_exports_restore_all_six_without_step(self):
        def policy():
            result = torch.nn.Module()
            for name in ('q_proj', 'v_proj'):
                projection = torch.nn.Module(); projection.lora_A = torch.nn.Linear(2, 32, bias=False, dtype=torch.bfloat16)
                projection.lora_B = torch.nn.Linear(32, 2, bias=False, dtype=torch.bfloat16); result.add_module(name, projection)
            return result
        original_policy = policy(); optimizer = torch.optim.AdamW(original_policy.parameters(), lr=1e-5)
        sum(p.float().square().sum() for p in original_policy.parameters()).backward(); optimizer.step()
        group, proof, native_path = self.proof(); proof['density_basis'] = learner.HEAD_MODE
        for previous in (original, single):
            previous.configure_policy_factory(learner.POLICY_FACTORIES[0])
            output = self.directory / ('CPU-export-' + previous.CONTRACT['kind'])
            adapter_sha = previous.save_adapter(original_policy, output, previous.BASE)
            states = {str(rank): previous.save_rank_state(optimizer, output, rank, 'cpu') for rank in range(6)}
            native_path.write_text(json.dumps(proof))
            metadata = {'contract': previous.CONTRACT, 'base_sha256': 'a' * 64, 'policy_version': 'iteration-1',
                'adapter_sha256': adapter_sha, 'applied_prepared_sha256': [learner.old.file_sha256(self.path)], 'updates_completed': 1,
                'source_sha256': json.loads(previous.SOURCE_RECORD.read_text())['source_sha256'], 'rank_state_sha256': states,
                'runtime_contract': {**previous.CONTRACT, 'policy_version': 'base', 'next_policy_version': 'iteration-1',
                    'prepared_sha256': learner.old.file_sha256(self.path), 'native_current_values_path': str(native_path),
                    'native_current_values_sha256': learner.old.file_sha256(native_path),
                    'acting_calls': group['total_raw_agent_calls'], 'action_tokens': group['total_raw_agent_actions']}}
            (output / 'training_state.json').write_text(json.dumps(metadata))
            source_record = self.directory / 'CPU-multi-source.json'
            source_record.write_text(json.dumps({'kind': 'PP1_three_actor_K6_v1_CPU_candidate', 'CPU_checks_status': 'pass',
                'CUDA_initialized': False, 'source_sha256': {str(Path(learner.__file__).relative_to(learner.ROOT)): learner.old.file_sha256(Path(learner.__file__))}}))
            receipt = self.directory / 'CPU-multi-explicit-resume.json'; before = {p.name: learner.old.file_sha256(p) for p in output.iterdir()}
            with patch.object(learner, 'SOURCE_RECORD', source_record):
                row = compatibility.make_compatibility(output, source_record); receipt.write_text(json.dumps(row))
                self.assertEqual(row['original_native_proof']['acting_pp_ranks'], [0, 1, 2])
                self.assertFalse(row['new_three_actor_native_runtime_qualified']); self.assertEqual(row['optimizer_steps'], 0)
                learner._RESUME_COMPATIBILITY = None
                with self.assertRaisesRegex(ValueError, 'explicit --resume-compatibility'):
                    learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, 'b' * 64)
                learner._RESUME_COMPATIBILITY = receipt
                self.assertEqual(learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, 'b' * 64), metadata)
                with self.assertRaisesRegex(ValueError, 'already-consumed'):
                    learner.verify_resume(output, 'iteration-1', adapter_sha, 'a' * 64, metadata['applied_prepared_sha256'][0])
                for rank in range(6):
                    restored = policy(); restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=1e-5)
                    learner.restore_resume(restored, restored_optimizer, output, rank, 'cpu')
                    for name, tensor in original_policy.state_dict().items(): self.assertTrue(torch.equal(tensor, restored.state_dict()[name]))
                    for saved, loaded in zip(optimizer.state.values(), restored_optimizer.state.values()):
                        for name, tensor in saved.items(): self.assertTrue(torch.equal(tensor, loaded[name]))
                        self.assertEqual(int(loaded['step']), 1)
                    self.assertTrue(torch.equal(torch.get_rng_state(), torch.load(output / f'rng-rank{rank}.pt', weights_only=True)['cpu']))
                rank5 = output / 'rng-rank5.pt'; raw = rank5.read_bytes(); rank5.write_bytes(raw + b'changed')
                with self.assertRaisesRegex(ValueError, 'optimizer/RNG state changed'):
                    compatibility.verify_compatibility(receipt, output, learner.CONTRACT, source_record)
                rank5.write_bytes(raw)
            self.assertEqual(before, {p.name: learner.old.file_sha256(p) for p in output.iterdir()})
        changed = {**single.CONTRACT, 'steps_per_fresh_complete_group': 2}
        with self.assertRaises(ValueError): compatibility.contract_delta(changed, learner.CONTRACT)


if __name__ == '__main__': unittest.main()
