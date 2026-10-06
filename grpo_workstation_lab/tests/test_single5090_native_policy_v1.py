"""PP1 actual geometry, unchanged source checks and selected updated proofs."""
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import shutil
import unittest
import uuid
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'grpo_workstation_lab/orchestration')]
import torch
import single5090_native_resident_v1 as resident
import single5090_native_policy_geometry_v1 as geometry
import single5090_native_policy_verify_v1 as verify
from grpo_workstation_lab.tests import test_vllm30_v2_resident_identity_v3 as old


def runner_fixture():
    runner = old.fixture(0)
    runner.vllm_config.parallel_config.pipeline_parallel_size = 1
    runner.vllm_config.model_config.max_model_len = 32768
    text = runner.model.language_model.model
    text.start_layer, text.end_layer = 0, 60
    base = text.layers[0]
    text.layers = [old.typed('vllm.model_executor.models.gemma4', 'Gemma4DecoderLayer',
        layer_idx=i, input_layernorm=base.input_layernorm) for i in range(60)]
    for rank in range(3):
        layer = old.fixture(rank).model.language_model.model.layers[rank * 20]
        layer.layer_idx = rank * 20
        text.layers[rank * 20] = layer
    return runner


def adapter_receipt():
    export = {key: key for key in ('path', 'policy_version', 'alias', 'adapter_tensor_sha256', 'adapter_file_sha256')}
    export.update(rank=32, alpha=64, files_sha256={'config': 'c' * 64})
    names = {f'base_model.model.model.language_model.layers.{layer}.self_attn.{target}.lora_{letter}.weight'
        for layer in (0, 20, 40) for target in ('q_proj', 'v_proj') for letter in ('A', 'B')}
    row = {'pp_rank': 0, 'selected_adapter_layers': [0, 20, 40],
        'selected_resident_adapter_modules': [f'language_model.model.layers.{layer}.self_attn.qkv_proj' for layer in (0, 20, 40)],
        'adapter_identity': export, 'selected_resident_adapter_bytes_verified': True,
        'actual_token_mapping_adapter_id': 1, 'loaded_lora_adapter_ids': [1], 'active_gpu_slot': 0,
        'selected_resident_adapter_tensors': [{'source_name': name, 'byte_equal': True, 'resident_sha256': 'd' * 64,
            'nonzero_elements': 4, 'B_scaling_folded': 2 if '.lora_B.' in name else None} for name in names]}
    return row, export


class SinglePolicyChecks(unittest.TestCase):
    def tearDown(self):
        self.assertFalse(torch.cuda.is_initialized())

    def test_actual_reader_selects_original_three_ranges_and_retains_PP3_rejection(self):
        runner = runner_fixture()
        with self.assertRaisesRegex(ValueError, 'configuration differs'):
            resident.previous.capture_base_resident(runner, pp_rank=0, vllm_root=old.VLLM, require_cuda=False)
        before = resident.capture_base_resident(runner, pp_rank=0, vllm_root=old.VLLM, require_cuda=False)
        self.assertEqual(before['pp_layers'], [0, 60])
        self.assertEqual(len(before['selected_tensors']), 9)
        self.assertEqual(len(before['full60_layer_identity']), 60)
        self.assertFalse(before['full_resident_weight_equivalence_verified'])
        post = resident.capture_after_request(runner, pp_rank=0, before=before, vllm_root=old.VLLM, require_cuda=False)
        self.assertTrue(post['all60_layer_identity_unchanged'])
        with self.assertRaisesRegex(ValueError, 'All60 actual decoder identities'):
            geometry.validate_resident(before)  # CPU witnesses cannot qualify as GPU resident proof.

    def test_missing_decoder_index_partition_and_cuda_are_refused(self):
        for change in ('missing', 'wrong_index', 'partial', 'wrong_rank', 'cuda'):
            runner = runner_fixture()
            if change == 'missing': runner.model.language_model.model.layers[59] = None
            if change == 'wrong_index': runner.model.language_model.model.layers[59].layer_idx = 58
            if change == 'partial': runner.model.language_model.model.end_layer = 20
            with self.subTest(change=change), self.assertRaises(ValueError):
                resident.capture_base_resident(runner, pp_rank=1 if change == 'wrong_rank' else 0,
                    vllm_root=old.VLLM, require_cuda=change == 'cuda')

    def test_base_byte_quant_and_all60_post_identity_changes_fail(self):
        for change in ('base_byte', 'quant', 'all60_identity', '64k', 'loaded_adapter'):
            runner = runner_fixture()
            before = resident.capture_base_resident(runner, pp_rank=0, vllm_root=old.VLLM, require_cuda=False)
            text = runner.model.language_model.model
            if change == 'base_byte':
                with torch.no_grad(): text.layers[40].input_layernorm.weight[0] += 1
            if change == 'quant': text.layers[20].self_attn.o_proj.scheme.group_size = 64
            if change == 'all60_identity': text.layers[59].layer_idx = 0
            if change == '64k': runner.vllm_config.model_config.max_model_len = 65536
            if change == 'loaded_adapter': runner.lora_manager.list_adapters = lambda: {1}
            with self.subTest(change=change), self.assertRaises(ValueError):
                resident.capture_after_request(runner, pp_rank=0, before=before, vllm_root=old.VLLM, require_cuda=False)

    def test_PP3_binding_relabel_requires_full_explicit_PP1_schema(self):
        actor = {'artifact_root': str(geometry.common.LAB / 'experiments/CPU-PP1-BINDING'),
            'owner_path': str(geometry.common.LAB / 'experiments/CPU-PP1-BINDING/parent_owned_v1.json'),
            'base_url': 'http://127.0.0.1:8048/v1', 'unit': 'grpo-lab-cpu-pp1-binding.service',
            'native_capture_required': True, 'workers': [{'pp_rank': 0, 'pid': os.getpid()}]}
        binding = {'schema_version': 2, 'root_authorized_once': True, 'native_policy_geometry': copy.deepcopy(geometry.GEOMETRY),
            'acting': actor, 'summary': actor, 'policy': {'version': 'base', 'alias': geometry.common.MODEL, 'checkpoint': 'base-id'}}
        geometry.validate_binding(binding)
        for change in ('schema', 'head_rank', 'worker', 'range'):
            wrong = copy.deepcopy(binding)
            if change == 'schema': wrong['schema_version'] = 1
            if change == 'head_rank': wrong['native_policy_geometry']['head_pp_rank'] = 2
            if change == 'worker': wrong['acting']['workers'].append({'pp_rank': 1, 'pid': 91})
            if change == 'range': wrong['native_policy_geometry']['text_layer_range'] = [0, 20]
            with self.subTest(change=change), self.assertRaises(ValueError): geometry.validate_binding(wrong)
        with self.assertRaises(ValueError): geometry.common.validate_binding(binding)

    def test_actual_capacity_prerequisite_never_counts_as_policy_qualification(self):
        with tempfile.TemporaryDirectory(dir=geometry.common.LAB / 'experiments', prefix='CPU-PP1-CAPACITY-') as directory:
            path = Path(directory) / 'CPU-capacity-fixture.json'
            row = {'status': 'actual_single5090_numeric32768_capacity_pass', 'input_tokens': 32760,
                'output_tokens': 8, 'combined_tokens': 32768, 'min_peak_free_bound_bytes': 2 * 2**30,
                'policy_density_qualified': False, 'optimizer_admission': False,
                'resident': {'text_start_layer': 0, 'text_end_layer': 60, 'layer_count': 60}}
            path.write_text(json.dumps(row))
            spec = {'path': str(path), 'sha256': verify.source.sha(path)}
            self.assertFalse(geometry.capacity_gate(spec)['policy_density_qualified'])
            row['min_peak_free_bound_bytes'] -= 1
            path.write_text(json.dumps(row)); spec['sha256'] = verify.source.sha(path)
            with self.assertRaisesRegex(ValueError, 'capacity prerequisite'): geometry.capacity_gate(spec)
            with self.assertRaises(ValueError): geometry.capacity_gate({'path': str(path), 'sha256': '0' * 64})

    def test_three_range_adapter_byte_scaling_mapping_and_nonzero_guards(self):
        row, export = adapter_receipt()
        verify.verify_adapter_finish(row, export)
        for change in ('mapping', 'rank', 'missing_range', 'scaling', 'zero_B', 'module'):
            wrong = copy.deepcopy(row)
            if change == 'mapping': wrong['actual_token_mapping_adapter_id'] = 0
            if change == 'rank': wrong['pp_rank'] = 2
            if change == 'missing_range': wrong['selected_resident_adapter_tensors'].pop()
            if change == 'scaling': next(x for x in wrong['selected_resident_adapter_tensors'] if '.lora_B.' in x['source_name'])['B_scaling_folded'] = 1
            if change == 'zero_B':
                for tensor in wrong['selected_resident_adapter_tensors']:
                    if '.lora_B.' in tensor['source_name']: tensor['nonzero_elements'] = 0
            if change == 'module': wrong['selected_resident_adapter_modules'][2] = 'wrong-module'
            with self.subTest(change=change), self.assertRaises(ValueError): verify.verify_adapter_finish(wrong, export)

    def test_opted_in_site_orders_activation_resident_head_finish_and_refuses_changed_source(self):
        import native_current_head_capture_v1 as head
        import native_current_head_scheduler_finish_v1 as finish
        import vllm30_v2_activation_v5 as activation
        import vllm30_v2_resident_hook_v5 as hook
        artifact = geometry.common.LAB / 'experiments' / ('RESUMHEADPP1CPU' + uuid.uuid4().hex[:10].upper())
        artifact.mkdir(mode=0o700)
        for name in ('imports', 'resident', 'capture'): (artifact / name).mkdir(mode=0o700)
        site = ROOT / 'grpo_workstation_lab/adapters/single5090_native_policy_site_v1/sitecustomize.py'
        paths = (site, Path(geometry.__file__), Path(resident.__file__), Path(verify.__file__))
        manifest = {'id': artifact.name, 'unit': 'grpo-lab-' + artifact.name.lower() + '.service',
            'actor_manifest_kind': 'single5090_native_current_head_actor_v1', 'root_authorized_once': True,
            'native_policy_geometry': geometry.GEOMETRY, 'actual_single5090_capacity': {'sha256': 'c' * 64},
            'current_head_capture': {'policy_version': 'base'},
            'source_sha256': {str(path.relative_to(ROOT)): verify.source.sha(path) for path in paths}}
        manifest_path = artifact / 'manifest.json'
        manifest_path.write_text(json.dumps(manifest))
        environment = {'GRPO_LAB_V2_RESIDENT_ENABLE': '1', 'INVOCATION_ID': 'a' * 32, 'CUDA_VISIBLE_DEVICES': '0',
            'GRPO_LAB_CURRENT_HEAD_MANIFEST': str(manifest_path), 'GRPO_LAB_V2_IMPORT_DIR': str(artifact / 'imports'),
            'GRPO_LAB_V2_RESIDENT_DIR': str(artifact / 'resident'), 'GRPO_LAB_CAPTURE_DIR': str(artifact / 'capture')}
        original_read = Path.read_text
        def read(path, *args, **kwargs):
            if path == Path('/proc/self/cgroup'): return manifest['unit']
            return original_read(path, *args, **kwargs)
        original = {name: getattr(hook, name) for name in ('capture_base_resident', 'capture_after_request', 'ResidentGuardError')}
        events = []
        def head_installed():
            self.assertIs(hook.capture_base_resident, resident.capture_base_resident)
            self.assertIs(hook.capture_after_request, resident.capture_after_request)
            events.append('head')
        try:
            with patch.dict(os.environ, environment), patch.object(Path, 'read_text', read), \
                patch.object(geometry, 'capacity_gate', return_value={'CPU_fixture_only': True}), \
                patch.object(activation, 'activate', side_effect=lambda: events.append('activation')), \
                patch.object(head, 'install', side_effect=head_installed), \
                patch.object(finish, 'install', side_effect=lambda: events.append('finish')):
                exec(compile(original_read(site), str(site), 'exec'), {'__file__': str(site)})
                self.assertEqual(events, ['activation', 'head', 'finish'])
                scope = verify.source.load(artifact / 'imports' / f'pp1-policy-scope-{os.getpid()}.json')
                self.assertEqual(scope['native_policy_geometry'], geometry.GEOMETRY)
                manifest['source_sha256'][str(site.relative_to(ROOT))] = '0' * 64
                manifest_path.write_text(json.dumps(manifest))
                with patch.object(os, '_exit', side_effect=RuntimeError('CPU-exit86')), patch.object(os, 'write'), \
                    self.assertRaisesRegex(RuntimeError, 'CPU-exit86'):
                    exec(compile(original_read(site), str(site), 'exec'), {'__file__': str(site)})
                self.assertEqual(events, ['activation', 'head', 'finish'])
        finally:
            for name, value in original.items(): setattr(hook, name, value)
            shutil.rmtree(artifact)

    def test_full_updated_original_HTTP_head_native_activation_and_post_join(self):
        from grpo_workstation_lab.tests.test_native_current_head_adapter_v1 import UpdatedHeadChecks
        fixture = UpdatedHeadChecks('test_complete_synthetic_updated_HTTP_current_head_and_all3PP_adapter_join')
        fixture.setUp()
        try:
            fixture.test_complete_synthetic_updated_HTTP_current_head_and_all3PP_adapter_join()
            artifact = fixture.directory / 'actor'
            def put(path, row):
                path.write_text(json.dumps(row)); return {'path': str(path), 'sha256': verify.source.sha(path)}
            manifest = verify.source.load(artifact / 'manifest.json')
            manifest.update(actor_manifest_kind='single5090_native_current_head_actor_v1',
                native_policy_geometry=copy.deepcopy(geometry.GEOMETRY))
            capacity = {'status': 'actual_single5090_numeric32768_capacity_pass', 'input_tokens': 32760,
                'output_tokens': 8, 'combined_tokens': 32768, 'min_peak_free_bound_bytes': 2 * 2**30,
                'policy_density_qualified': False, 'optimizer_admission': False,
                'resident': {'text_start_layer': 0, 'text_end_layer': 60, 'layer_count': 60}}
            manifest['actual_single5090_capacity'] = put(artifact / 'CPU_capacity_fixture.json', capacity)
            source_paths = (Path(verify.__file__), Path(geometry.__file__), Path(resident.__file__),
                ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_activation_v5.py')
            manifest['source_sha256'].update({str(path.relative_to(ROOT)): verify.source.sha(path) for path in source_paths})
            manifest_sha = put(artifact / 'manifest.json', manifest)['sha256']
            put(artifact / 'parent_admission_v1.json', {'manifest_sha256': manifest_sha})
            owner = verify.source.load(artifact / 'parent_owned_v1.json')
            pid = os.getpid()
            argv = ['vllm', 'serve', '--pipeline-parallel-size', '1', '--tensor-parallel-size', '1',
                '--max-model-len', '32768', '--max-lora-rank', '32', '--lora-dtype', 'bfloat16',
                '--logprobs-mode', 'raw_logprobs', '--no-async-scheduling', '--enable-lora']
            config = put(artifact / 'server_config.json', {'argv': argv})
            row = resident.capture_base_resident(runner_fixture(), pp_rank=0, vllm_root=old.VLLM, require_cuda=False)
            row.update(pid=pid, pp_rank=0, boot_id='a' * 16, invocation_id=owner['invocation_id'], time_ns=3)
            # Synthetic saved rows test parser joins only; no CUDA qualification.
            for layer in row['full60_layer_identity']: layer['norm_device'] = 'cuda:0'
            r_spec = put(artifact / 'resident' / f'resident-pp0-{pid}.json', row)
            oldpost_path = next((artifact / 'resident').glob(f'post-request-pp2-{pid}-*.json'))
            post = verify.source.load(oldpost_path)
            native = post['native_request_id']; digest = hashlib.sha256(native.encode()).hexdigest()
            pre_path = next((artifact / 'resident').glob(f'request-pp2-{pid}-*.json'))
            pre = verify.source.load(pre_path)
            pre.update(pp_rank=0, resident_receipt_sha256=r_spec['sha256'])
            a_spec = put(artifact / 'resident' / f'request-pp0-{pid}-{digest}.json', pre)
            adapter, _ = adapter_receipt()
            post.update({key: value for key, value in adapter.items() if key != 'adapter_identity'})
            post.update(adapter_identity=verify.previous.contract.export_identity(manifest), pp_rank=0,
                resident_receipt_sha256=r_spec['sha256'], request_receipt_sha256=a_spec['sha256'],
                all60_layer_identity_unchanged=True, actual_token_mapping_adapter_id=1)
            b_path = artifact / 'resident' / f'post-request-pp0-{pid}-{digest}.json'
            put(b_path, post)
            for path in (artifact / 'capture').glob('current-head-*.json'):
                record = verify.source.load(path); record['actor_manifest_sha256'] = manifest_sha
                put(path, record)
            raw_path = next((artifact / 'capture').glob('current-head-raw-*.json'))
            commit_path = next((artifact / 'capture').glob('current-head-worker-*.json'))
            commit = verify.source.load(commit_path); commit['raw_current_receipt_sha256'] = verify.source.sha(raw_path)
            put(commit_path, commit)
            install_path = artifact / 'imports' / f'current-head-{pid}.json'
            install = verify.source.load(install_path)
            install.update(manifest_sha256=manifest_sha, source_sha256=manifest['source_sha256'])
            put(install_path, install)
            put(artifact / 'imports' / f'pp1-policy-scope-{pid}.json', {'pid': pid,
                'invocation_id': owner['invocation_id'], 'manifest_sha256': manifest_sha,
                'source_sha256': manifest['source_sha256'], 'native_policy_geometry': geometry.GEOMETRY,
                'actual_single5090_capacity_sha256': manifest['actual_single5090_capacity']['sha256'],
                'policy_version': manifest['current_head_capture']['policy_version']})
            installed = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'
            staged = ROOT / 'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5'
            common = {'schema_version': 1, 'pid': pid, 'boot_id': 'a' * 16,
                'invocation_id': owner['invocation_id'], 'vllm_version': '0.30.0'}
            put(artifact / 'imports' / f'activate-{pid}-{"a" * 16}.json',
                {**common, 'event': 'overlay_activated', 'installed_root': str(installed), 'staged_root': str(staged), 'time_ns': 1})
            put(artifact / 'imports' / f'import-{pid}-{"a" * 16}-vllm_v1_worker_gpu_model_runner.json',
                {**common, 'event': 'module_imported', 'module': 'vllm.v1.worker.gpu.model_runner',
                'module_file': str(staged / 'vllm/v1/worker/gpu/model_runner.py'),
                'installed_sha256': verify.source.sha(installed / 'vllm/v1/worker/gpu/model_runner.py'),
                'staged_sha256': verify.source.sha(staged / 'vllm/v1/worker/gpu/model_runner.py'), 'time_ns': 2})
            service = {'artifact_root': str(artifact), 'owner_path': str(artifact / 'parent_owned_v1.json'),
                'original_service_owner': owner, 'unit': owner['unit'], 'base_url': 'http://127.0.0.1:9999/v1',
                'server_config_sha256': config['sha256'], 'workers': [{'pid': pid, 'pp_rank': 0,
                    'resident_path': r_spec['path'], 'resident_sha256': r_spec['sha256']}], 'native_capture_required': True}
            proof_path = ROOT / 'grpo_workstation_lab/reports/root_current_model_full_hash_and_identity_resume_v2.json'
            cfg = manifest['current_head_capture']
            binding = {'schema_version': 2, 'root_authorized_once': True, 'native_policy_geometry': geometry.GEOMETRY,
                'acting': service, 'summary': service, 'policy': {'version': cfg['policy_version'],
                    'alias': cfg['policy_alias'], 'checkpoint': cfg['policy_checkpoint']},
                'current_checkpoint_full_hash_and_identity': {'path': str(proof_path), 'sha256': verify.source.sha(proof_path)}}
            raw = verify.source.load(raw_path)
            case = {'prompt': [1, 2], 'generated': [2], 'server_scores': [raw['current_native_logprob']], 'action_positions': [2]}
            http = {'path': str(artifact / 'actual_HTTP.json'), 'sha256': verify.source.sha(artifact / 'actual_HTTP.json')}
            verify.previous.base.receipt_index.cache_clear()
            result = verify.verify_call(binding, case, http)
            self.assertTrue(result['strict_current_native_vs_behavior']['strict_selected_actions_pass'])
            self.assertEqual(len(result['allPP1_policy_receipts']), 1)
            original_http = verify.source.load(http['path'])
            joined = verify.native_join(binding, json.loads(original_http['request_body_utf8']), json.loads(original_http['response_body_utf8']))
            self.assertEqual(joined['native']['generated_token_ids'], [2])
            self.assertEqual(len(joined['all_pp']), 1)
            post['actual_token_mapping_adapter_id'] = 0; put(b_path, post)
            with self.assertRaisesRegex(ValueError, 'byte/mapping'): verify.verify_call(binding, case, http)
            post['actual_token_mapping_adapter_id'] = 1; post['all60_layer_identity_unchanged'] = False; put(b_path, post)
            with self.assertRaisesRegex(ValueError, 'all60 identity'): verify.verify_call(binding, case, http)

            # Exercise the separate base branch with the same saved synthetic
            # logits/tokens and a zero-adapter pre/post chain.
            cfg = {'enabled': True, 'density_basis': verify.previous.base.head.BASIS, 'policy_version': 'base',
                'policy_alias': geometry.common.MODEL, 'policy_checkpoint': 'CPU-original-base-policy',
                'base_checkpoint_sha256': verify.previous.base.head.BASE_SHA,
                'single_update_only': True, 'combined_token_ceiling': 32768}
            manifest['current_head_capture'] = cfg
            manifest_sha = put(artifact / 'manifest.json', manifest)['sha256']
            put(artifact / 'parent_admission_v1.json', {'manifest_sha256': manifest_sha})
            common_base = {'schema_version': 1, 'pid': pid, 'pp_rank': 0, 'boot_id': 'a' * 16,
                'invocation_id': owner['invocation_id'], 'policy_version': 'base', 'loaded_lora_adapter_ids': [],
                'native_request_id': native, 'resident_receipt_sha256': r_spec['sha256']}
            pre = {**common_base, 'event': 'zero_adapter_request_registered', 'lora_request': None,
                'prompt_sha256': raw['prompt_sha256'], 'prompt_token_count': 2, 'time_ns': 4}
            a_spec = put(artifact / 'resident' / f'request-pp0-{pid}-{digest}.json', pre)
            post = {**common_base, 'event': 'selected_base_unchanged_after_native_finish', 'time_ns': 5,
                'request_receipt_sha256': a_spec['sha256'], 'selected_base_identity_unchanged': True,
                'all60_layer_identity_unchanged': True, 'selected_tensors': row['selected_tensors'], 'quant_samples': row['quant_samples']}
            put(b_path, post)
            for path in (raw_path, commit_path):
                record = verify.source.load(path)
                record.update(actor_manifest_sha256=manifest_sha, policy_version='base', policy_checkpoint=cfg['policy_checkpoint'])
                put(path, record)
            commit = verify.source.load(commit_path); commit['raw_current_receipt_sha256'] = verify.source.sha(raw_path)
            put(commit_path, commit)
            install.update(manifest_sha256=manifest_sha)
            put(install_path, install)
            scope_path = artifact / 'imports' / f'pp1-policy-scope-{pid}.json'
            scope = verify.source.load(scope_path); scope.update(manifest_sha256=manifest_sha, policy_version='base')
            put(scope_path, scope)
            binding['policy'] = {'version': 'base', 'alias': cfg['policy_alias'], 'checkpoint': cfg['policy_checkpoint']}
            body, response = json.loads(original_http['request_body_utf8']), json.loads(original_http['response_body_utf8'])
            body['model'] = response['model'] = cfg['policy_alias']
            request_bytes, response_bytes = json.dumps(body), json.dumps(response)
            http = put(artifact / 'CPU_base_HTTP_fixture.json', {**original_http,
                'request_body_utf8': request_bytes, 'response_body_utf8': response_bytes,
                'request_body_sha256': hashlib.sha256(request_bytes.encode()).hexdigest(),
                'response_body_sha256': hashlib.sha256(response_bytes.encode()).hexdigest()})
            verify.previous.base.receipt_index.cache_clear()
            result = verify.verify_call(binding, case, http)
            self.assertTrue(result['strict_current_native_vs_behavior']['strict_selected_actions_pass'])
            self.assertEqual(verify.native_join(binding, body, response)['native']['generated_token_ids'], [2])
            post['selected_tensors'] = post['selected_tensors'][:-1]; put(b_path, post)
            with self.assertRaisesRegex(ValueError, 'immutability'): verify.verify_call(binding, case, http)
        finally:
            fixture.tearDown(); verify.previous.base.receipt_index.cache_clear()


if __name__ == '__main__': unittest.main()
