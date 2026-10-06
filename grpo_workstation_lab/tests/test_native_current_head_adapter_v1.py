"""Exact updated export, immutability, selected adapter proof and unchanged scorer."""
import ast
import copy
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'adapters'))
import torch
from safetensors.torch import save_file
import native_current_head_adapter_contract_v1 as contract
import native_current_head_adapter_capture_v1 as capture
import native_current_head_adapter_resident_v1 as resident
import native_current_head_policy_verify_v1 as policy
import check_nonzero_lora


class UpdatedHeadChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=contract.source.LAB / 'experiments', prefix='CPU-UPDATED-HEAD-')
        self.directory = Path(self.temp.name)
        self.names = {f'base_model.model.model.language_model.layers.0.self_attn.{target}.lora_{letter}.weight': (2, 2)
            for target in ('q_proj', 'v_proj') for letter in ('A', 'B')}
        values = {name: torch.ones(shape, dtype=torch.bfloat16) for name, shape in self.names.items()}
        save_file(values, self.directory / 'adapter_model.safetensors')
        digest = hashlib.sha256()
        for name in sorted(values):
            digest.update(name.encode()); digest.update(values[name].view(torch.uint8).numpy().tobytes())
        self.tensor_sha = digest.hexdigest()
        config = {'r': 32, 'lora_alpha': 64, 'target_modules': ['q_proj', 'v_proj'], 'bias': 'none',
            'lora_dropout': 0, 'peft_type': 'LORA', 'base_model_name_or_path': str(contract.source.ROOT / 'models' / contract.source.MODEL)}
        adapter = {'adapter_dtype': 'bfloat16', 'tensor_sha256': self.tensor_sha,
            'safetensors_file_sha256': contract.source.sha(self.directory / 'adapter_model.safetensors')}
        state = {'contract': {'kind': 'resum_grpo_training_native_value_v4', 'rank': 32, 'alpha': 64,
            'base_model': contract.source.MODEL, 'group_size': 6, 'world_size': 6, 'combined_token_ceiling': 32768,
            'steps_per_fresh_complete_group': 1, 'same_group_reuse': False, 'native_exact_backward_claim': False},
            'base_sha256': contract.BASE_SHA, 'policy_version': 'iteration-1', 'adapter_sha256': self.tensor_sha,
            'status': 'update_export_reload_complete_gpu_resume_evaluation_still_required',
            'applied_prepared_sha256': ['a' * 64], 'updates_completed': 1,
            'rank_state_sha256': {str(rank): {'optimizer': 'b' * 64, 'rng': 'c' * 64} for rank in range(6)}}
        for name, value in zip(contract.FILES[1:], (config, adapter, state), strict=True):
            (self.directory / name).write_text(json.dumps(value))
        self.manifest = {'current_head_capture': {'policy_version': 'iteration-1', 'policy_alias': 'gemma-current-iteration-1',
            'policy_checkpoint': self.tensor_sha, 'base_checkpoint_sha256': contract.BASE_SHA, 'adapter_lora_id': 1,
            'adapter_directory': str(self.directory), 'adapter_files_sha256': {name: contract.source.sha(self.directory / name) for name in contract.FILES}}}
        contract._cached_export_identity.cache_clear()
        self.shapes = patch.object(check_nonzero_lora, 'expected_shapes', return_value=self.names)
        self.shapes.start()

    def tearDown(self):
        self.shapes.stop(); contract._cached_export_identity.cache_clear(); self.temp.cleanup()
        self.assertFalse(torch.cuda.is_initialized())

    def test_real_BF16_export_identity_is_cached_once_and_immutable(self):
        first = contract.export_identity(self.manifest)
        self.assertEqual(first['adapter_tensor_sha256'], self.tensor_sha)
        self.assertEqual(first['nonzero_B_elements'], 8)
        with patch.object(contract, '_read_export_identity', side_effect=AssertionError('repeat full adapter hash')):
            self.assertIs(contract.export_identity(self.manifest), first)
        (self.directory / 'adapter_config.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'export changed'):
            contract.export_identity(self.manifest)

    def test_wrong_checkpoint_and_non_native_export_history_are_rejected(self):
        wrong = copy.deepcopy(self.manifest); wrong['current_head_capture']['policy_checkpoint'] = 'f' * 64
        with self.assertRaisesRegex(ValueError, 'export identity'):
            contract.export_identity(wrong)
        state = json.loads((self.directory / 'training_state.json').read_text())
        state['contract']['kind'] = 'genuine_K6_engineering_update_v26'
        (self.directory / 'training_state.json').write_text(json.dumps(state))
        wrong = copy.deepcopy(self.manifest)
        wrong['current_head_capture']['adapter_files_sha256']['training_state.json'] = contract.source.sha(self.directory / 'training_state.json')
        with self.assertRaisesRegex(ValueError, 'native-value'):
            contract.export_identity(wrong)

    def test_zero_B_export_cannot_be_admitted_as_updated_policy(self):
        values = {name: torch.zeros(shape, dtype=torch.bfloat16) if '.lora_B.' in name
            else torch.ones(shape, dtype=torch.bfloat16) for name, shape in self.names.items()}
        save_file(values, self.directory / contract.FILES[0])
        digest = hashlib.sha256()
        for name in sorted(values):
            digest.update(name.encode()); digest.update(values[name].view(torch.uint8).numpy().tobytes())
        checksum = digest.hexdigest()
        state = json.loads((self.directory / 'training_state.json').read_text())
        state['adapter_sha256'] = checksum
        adapter = json.loads((self.directory / 'adapter_manifest.json').read_text())
        adapter['tensor_sha256'] = checksum
        adapter['safetensors_file_sha256'] = contract.source.sha(self.directory / contract.FILES[0])
        for name, value in (('training_state.json', state), ('adapter_manifest.json', adapter)):
            (self.directory / name).write_text(json.dumps(value))
        wrong = copy.deepcopy(self.manifest)
        wrong['current_head_capture']['policy_checkpoint'] = checksum
        wrong['current_head_capture']['adapter_files_sha256'] = {name: contract.source.sha(self.directory / name) for name in contract.FILES}
        with self.assertRaisesRegex(ValueError, 'nonzero adapter'):
            contract.export_identity(wrong)

    def test_selected_adapter_ID_mapping_bytes_scope_and_B_scaling(self):
        export = contract.export_identity(self.manifest)
        receipt = {'pp_rank': 0, 'adapter_identity': export, 'selected_resident_adapter_bytes_verified': True,
            'actual_token_mapping_adapter_id': 1, 'loaded_lora_adapter_ids': [1], 'active_gpu_slot': 0,
            'resident_module_name': 'language_model.model.layers.0.self_attn.qkv_proj',
            'selected_resident_adapter_tensors': [{'source_name': name, 'byte_equal': True, 'resident_sha256': 'd' * 64,
                'B_scaling_folded': 2 if '.lora_B.' in name else None} for name in self.names]}
        policy.verify_adapter_finish(receipt, export)
        for changed in ({**receipt, 'actual_token_mapping_adapter_id': 0}, {**receipt, 'pp_rank': 1},
            {**receipt, 'loaded_lora_adapter_ids': []}, {**receipt, 'selected_resident_adapter_tensors': receipt['selected_resident_adapter_tensors'][:-1]}):
            with self.assertRaises(ValueError):
                policy.verify_adapter_finish(changed, export)
        wrong = copy.deepcopy(receipt)
        next(row for row in wrong['selected_resident_adapter_tensors'] if '.lora_B.' in row['source_name'])['B_scaling_folded'] = 1
        with self.assertRaisesRegex(ValueError, 'byte/mapping'):
            policy.verify_adapter_finish(wrong, export)

    def test_updated_head_changes_only_version_metadata_and_reuses_exact_scorer(self):
        old = ast.unparse(ast.parse(inspect.getsource(capture._previous_head.observe_native_call)))
        new = ast.unparse(capture._tree)
        self.assertEqual(old.replace("'policy_version': 'base'", "'policy_version': _manifest['current_head_capture']['policy_version']", 1), new)
        self.assertEqual(capture.independent_logprob.__code__, capture._previous_head.independent_logprob.__code__)
        self.assertIs(capture.install.__globals__, capture.__dict__)
        self.assertIs(resident.loaded_adapter_proof.__globals__, resident.__dict__)
        self.assertEqual(resident.loaded_adapter_proof.__code__, resident._previous_resident.loaded_adapter_proof.__code__)

    def test_final_policy_dispatch_requires_actual_verifier_and_returns_exact_identity(self):
        basic = {'policy': {'version': 'base', 'alias': contract.source.MODEL, 'checkpoint': 'base-identity'}}
        trained = {'policy': {'version': 'iteration-1', 'alias': 'gemma-current-iteration-1', 'checkpoint': self.tensor_sha}}
        with patch.object(policy.base, 'verify_call', return_value={'current_native_logprobs': [-.2]}) as base_verify:
            result = policy.verify_call(basic, {}, {})
            self.assertEqual(result['verified_policy'], basic['policy']); self.assertTrue(result['current_policy_identity_verified'])
            base_verify.assert_called_once()
        with patch.object(policy, 'verify_updated_call', return_value={'current_native_logprobs': [-.3]}) as updated_verify:
            result = policy.verify_call(trained, {}, {})
            self.assertEqual(result['verified_policy'], trained['policy']); self.assertTrue(result['current_policy_identity_verified'])
            updated_verify.assert_called_once()
        with patch.object(policy, 'verify_updated_call', side_effect=ValueError('actual adapter missing')):
            with self.assertRaisesRegex(ValueError, 'adapter missing'):
                policy.verify_call(trained, {}, {})

    def test_complete_synthetic_updated_HTTP_current_head_and_all3PP_adapter_join(self):
        artifact = self.directory / 'actor'; artifact.mkdir()
        for name in ('capture', 'imports', 'resident'):
            (artifact / name).mkdir()
        def put(path, value):
            path.write_text(json.dumps(value)); return {'path': str(path), 'sha256': contract.source.sha(path)}
        manifest = copy.deepcopy(self.manifest)
        cfg = manifest['current_head_capture']
        cfg.update(enabled=True, density_basis=capture.BASIS, single_update_only=True, combined_token_ceiling=32768)
        pinned = (Path(capture.__file__), Path(contract.__file__), Path(capture._previous_head.__file__),
            Path(resident.__file__), Path(resident._previous_resident.__file__), Path(capture.ordinary.__file__),
            contract.source.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/v1/worker/gpu/sample/sampler.py')
        manifest['source_sha256'] = {str(path.relative_to(contract.source.ROOT)): contract.source.sha(path) for path in pinned}
        manifest_sha = put(artifact / 'manifest.json', manifest)['sha256']
        put(artifact / 'parent_admission_v1.json', {'manifest_sha256': manifest_sha})
        owner = {'invocation_id': 'CPU-updated-fixture', 'unit': 'grpo-lab-cpu-updated-head.service'}
        put(artifact / 'parent_owned_v1.json', owner)
        config = put(artifact / 'server_config.json', {'CPU_fixture': True})
        native, external, pid = 'native-test', 'chatcmpl-CPU-updated-fixture', os.getpid()
        digest = hashlib.sha256(native.encode()).hexdigest(); prompt_sha = hashlib.sha256(b'[1,2]').hexdigest()
        sampler = NS(_grpo_current_head_requests={native: {'prompt_token_count': 2, 'prompt_sha256': prompt_sha}},
            req_states=NS(total_len=NS(gpu=torch.tensor([2])), prompt_len=NS(gpu=torch.tensor([2]))),
            trace_replay_state=None, logprobs_mode='raw_logprobs', needs_logits_processing=[False],
            penalties_state=NS(use_penalty=[False]))
        batch = NS(req_ids=[native], idx_mapping_np=[0], num_draft_tokens=0,
            positions=torch.tensor([1]), logits_indices=torch.tensor([0]))
        output = NS(num_sampled=torch.tensor([1]), num_rejected=torch.tensor([0]), sampled_token_ids=torch.tensor([[2]]))
        def write(kind, request, position, row):
            path = artifact / 'capture' / f'{kind}-{pid}-{digest[:24]}-{position}.json'
            put(path, row); return path.name
        with patch.object(capture, '_manifest', manifest), patch.object(capture, '_artifact', artifact), \
            patch.dict(os.environ, {'INVOCATION_ID': owner['invocation_id']}), patch.object(capture.ordinary, '_write', side_effect=write):
            self.assertIs(capture.observe_native_call(lambda *_: output, sampler, torch.tensor([[0., 1., 2.]]), batch), output)
        raw_path = artifact / 'capture' / f'current-head-raw-{pid}-{digest[:24]}-0.json'
        raw = contract.source.load(raw_path)
        put(artifact / 'capture' / f'current-head-worker-{pid}-{digest[:24]}-0.json', {**raw,
            'raw_current_receipt': raw_path.name, 'raw_current_receipt_sha256': contract.source.sha(raw_path)})
        score = raw['current_native_logprob']
        controls = {'temperature': 1, 'top_p': 1, 'top_k': 0, 'min_p': 0, 'presence_penalty': 0,
            'frequency_penalty': 0, 'repetition_penalty': 1}
        body = {'model': cfg['policy_alias'], 'stream': False, 'n': 1, 'logprobs': True, 'top_logprobs': 0,
            'return_token_ids': True, 'return_tokens_as_token_ids': True, **controls}
        response = {'id': external, 'model': cfg['policy_alias'], 'prompt_token_ids': [1, 2],
            'choices': [{'index': 0, 'token_ids': [2], 'finish_reason': 'stop', 'stop_reason': None,
                'logprobs': {'content': [{'token': 'token_id:2', 'logprob': score}]}}], 'usage': {'completion_tokens': 1}}
        put(artifact / 'capture' / f'worker-{pid}-{digest[:24]}-0.json', {'kind': 'worker_step', 'pid': pid,
            'native_request_id': native, 'request_id': native, 'position': 0, 'sampled_token_id': 2,
            'raw_model_logprob': score, 'sampling_logprob': score, 'density_basis': 'neutral_raw_equals_sampling',
            'prompt_sha256': prompt_sha, 'prompt_token_count': 2, 'requested': controls,
            'effective': {'temperature': 1, 'top_p': 1, 'top_k': 3}})
        put(artifact / 'capture' / f'terminal-{pid}-{digest[:24]}-1.json', {'kind': 'native_terminal',
            'request_id': external, 'native_request_id': native, 'generated_token_ids': [2], 'finish_reason': 'stop'})
        put(artifact / 'imports' / f'current-head-{pid}.json', {'pid': pid, 'invocation_id': owner['invocation_id'],
            'manifest_sha256': manifest_sha, 'density_basis': capture.BASIS, 'source_sha256': manifest['source_sha256'],
            'policy_unchanged_single_update_required': True, 'trace_replay_enabled': False})
        proof_path = contract.source.LAB / 'reports/root_current_model_full_hash_and_identity_resume_v2.json'
        proof = contract.source.load(proof_path); identity = proof['current_file_identity']
        export = contract.export_identity(manifest); workers = []
        for rank, worker_pid in enumerate([91, 92, pid]):
            common = {'schema_version': 1, 'pid': worker_pid, 'pp_rank': rank,
                'invocation_id': owner['invocation_id'], 'boot_id': 'a' * 16}
            r = {**common, 'policy_version': 'base', 'loaded_lora_adapter_ids': [], 'checkpoint': {
                'device': identity['device'], 'inode': identity['inode'], 'size_bytes': identity['size'],
                'mtime_ns': identity['mtime_ns'], 'recorded_full_sha256': proof['sha256']}}
            r_spec = put(artifact / 'resident' / f'resident-pp{rank}-{worker_pid}.json', r)
            active = {**common, 'native_request_id': native, 'policy_version': cfg['policy_version'], 'request_lora_id': 1,
                'request_lora_alias': cfg['policy_alias'], 'request_lora_path': export['path'],
                'prompt_sha256': prompt_sha, 'prompt_token_count': 2, 'resident_receipt_sha256': r_spec['sha256']}
            a_spec = put(artifact / 'resident' / f'request-pp{rank}-{worker_pid}-{digest}.json',
                {**active, 'event': 'postupdate27_request_registered', 'time_ns': 1})
            names = [f'base_model.model.model.language_model.layers.{rank * 20}.self_attn.{target}.lora_{letter}.weight'
                for target in ('q_proj', 'v_proj') for letter in ('A', 'B')]
            post = {**active, 'event': 'postupdate27_native_request_finished', 'time_ns': 2,
                'request_receipt_sha256': a_spec['sha256'], 'selected_base_identity_unchanged': True,
                'adapter_identity': export, 'selected_resident_adapter_bytes_verified': True,
                'actual_token_mapping_adapter_id': 1, 'loaded_lora_adapter_ids': [1], 'active_gpu_slot': 0,
                'resident_module_name': f'language_model.model.layers.{rank * 20}.self_attn.qkv_proj',
                'selected_resident_adapter_tensors': [{'source_name': name, 'byte_equal': True,
                    'resident_sha256': 'd' * 64, 'B_scaling_folded': 2 if '.lora_B.' in name else None} for name in names]}
            put(artifact / 'resident' / f'post-request-pp{rank}-{worker_pid}-{digest}.json', post)
            workers.append({'pid': worker_pid, 'pp_rank': rank, 'resident_path': r_spec['path'], 'resident_sha256': r_spec['sha256']})
        service = {'artifact_root': str(artifact), 'owner_path': str(artifact / 'parent_owned_v1.json'),
            'original_service_owner': owner, 'unit': owner['unit'], 'base_url': 'http://127.0.0.1:9999/v1',
            'server_config_sha256': config['sha256'], 'workers': workers, 'native_capture_required': True}
        binding = {'schema_version': 1, 'root_authorized_once': True, 'acting': service, 'summary': service,
            'policy': {'version': cfg['policy_version'], 'alias': cfg['policy_alias'], 'checkpoint': cfg['policy_checkpoint']},
            'current_checkpoint_full_hash_and_identity': {'path': str(proof_path), 'sha256': contract.source.sha(proof_path)}}
        request_bytes, response_bytes = json.dumps(body), json.dumps(response)
        http = put(artifact / 'actual_HTTP.json', {'http_status': 200, 'endpoint': service['base_url'] + '/chat/completions',
            'request_body_utf8': request_bytes, 'response_body_utf8': response_bytes,
            'request_body_sha256': hashlib.sha256(request_bytes.encode()).hexdigest(),
            'response_body_sha256': hashlib.sha256(response_bytes.encode()).hexdigest()})
        case = {'prompt': [1, 2], 'generated': [2], 'server_scores': [score], 'action_positions': [2]}
        policy.base.receipt_index.cache_clear()
        # Activation origin has its own actual saved-worker regression; this is a synthetic updated-branch fixture.
        with patch.object(policy.base, 'activation_nonce', return_value='a' * 16):
            result = policy.verify_call(binding, case, http)
            self.assertEqual(result['current_native_logprobs'], [score]); self.assertEqual(result['verified_policy'], binding['policy'])
            self.assertEqual(len(result['all3PP_selected_nonzero_adapter_receipts']), 3)
            self.assertFalse(result['full_resident_adapter_equivalence_claim'])
            post['actual_token_mapping_adapter_id'] = 0
            put(artifact / 'resident' / f'post-request-pp2-{pid}-{digest}.json', post)
            with self.assertRaisesRegex(ValueError, 'byte/mapping'):
                policy.verify_call(binding, case, http)
        policy.base.receipt_index.cache_clear()


if __name__ == '__main__':
    unittest.main()
