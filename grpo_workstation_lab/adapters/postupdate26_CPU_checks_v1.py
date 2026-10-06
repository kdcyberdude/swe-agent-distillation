"""Focused source, alias and active-slot tamper checks; CUDA is never initialized."""
import ast
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
import postupdate26_actor_launcher_v1 as actor
import postupdate26_capture_runner_v1 as runner
import postupdate26_controls_v1 as controls
import postupdate26_resident_hook_v1 as hook
from check_nonzero_lora import expected_shapes
import qatservicev93_launcher as base_actor
import real5_capture_runner_v2 as transport


def must_reject(call):
    try:
        call()
    except ValueError:
        return
    raise AssertionError('invalid input was accepted')


def run():
    results = []
    selected = controls.validation_selection()
    assert len(selected) == 2 and len({row['repo'] for row in selected}) == 2
    assert actor.argv()[:-4] == base_actor.argv()
    assert actor.argv()[-4:] == ['--lora-modules', f'{controls.ALIAS}={controls.UPDATED}', '--lora-dtype', 'bfloat16']
    actor.verify_sources()
    results.append({'check': 'unchanged_matched_cast_actor_and_canonical_two_family_validation', 'status': 'pass'})

    for model in ('hosted_vllm/' + controls.MODEL, 'hosted_vllm/' + controls.ALIAS):
        agent = {'model': model, 'logprobs': True}
        assert runner.alias_request(agent) == (agent, 'agent')
    compactor = {'model': 'hosted_vllm/' + controls.MODEL, 'temperature': 1, 'top_p': 1,
        'extra_body': {'chat_template_kwargs': {'enable_thinking': False}}}
    request, role = runner.alias_request(compactor)
    assert role == 'frozen_compactor' and request['logprobs'] is True
    must_reject(lambda: runner.alias_request({**compactor, 'model': 'hosted_vllm/unrelated'}))
    results.append({'check': 'updated_alias_base_compactor_and_unauthorized_alias_rejection', 'status': 'pass'})

    with tempfile.TemporaryDirectory(prefix='grpo-postupdate26-transport-') as temporary:
        sent = []
        class Client:
            def send(self, request, **kwargs):
                sent.append(json.loads(request.read()))
                return SimpleNamespace(history=[], url=request.url, status_code=200, read=lambda: b'{"ok":true}')
        class URL:
            scheme, host, path = 'http', '127.0.0.1', '/v1/chat/completions'
            def __str__(self):
                return 'http://127.0.0.1:9999/v1/chat/completions'
        fn = runner.adapt_transport_capture(transport.install_http_capture)
        from types import FunctionType
        fn = FunctionType(fn.__code__, {**fn.__globals__, 'require_proxy': lambda *args: {'CPU_fixture': True}})
        fn(SimpleNamespace(Client=Client), Path(temporary))
        token = transport.REQUEST_KIND.set('agent')
        try:
            client = Client()
            for model in (controls.MODEL, controls.ALIAS):
                data = json.dumps({'model': model, 'stream': False}).encode()
                client.send(SimpleNamespace(method='POST', url=URL(), read=lambda: data))
            data = json.dumps({'model': 'unrelated_alias', 'stream': False}).encode()
            must_reject(lambda: client.send(SimpleNamespace(method='POST', url=URL(), read=lambda: data)))
            data = json.dumps({'model': controls.ALIAS, 'stream': True}).encode()
            must_reject(lambda: client.send(SimpleNamespace(method='POST', url=URL(), read=lambda: data)))
            assert [row['model'] for row in sent] == [controls.MODEL, controls.ALIAS]
            recorded = [json.loads(line) for line in (Path(temporary) / 'actual_http_calls.jsonl').read_text().splitlines()]
            assert len(recorded) == 2 and all(row['http_status'] == 200 for row in recorded)
        finally:
            transport.REQUEST_KIND.reset(token)
    results.append({'check': 'CPU_transport_fixture_base_updated_alias_raw_capture_and_wrong_alias_stream_rejection',
        'status': 'pass', 'actual_HTTP_sent': False})

    model_source = (controls.ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4_mm.py').read_text()
    assert '"model.language_model.": "language_model.model."' in model_source
    shapes = expected_shapes(json.loads((controls.BASE / 'config.json').read_text())['text_config'], 32)
    assert len(shapes) == 220
    mapped = {name.removeprefix('base_model.model.').replace('model.language_model.', 'language_model.model.', 1)
        for name in shapes}
    assert len(mapped) == 220 and all(name.startswith('language_model.model.layers.') for name in mapped)
    source = inspect.getsource(hook.bounded.capture_base_resident)
    patched = source.replace('if not hasattr(runner, "lora_manager") or runner.lora_manager.list_adapters():',
        'if not hasattr(runner, "lora_manager"):')
    namespace = dict(hook.bounded.__dict__)
    exec(compile(ast.parse(patched), hook.bounded.__file__, 'exec'), namespace)
    assert namespace['capture_base_resident'].__code__.co_code == hook._capture.__code__.co_code
    spec = importlib.util.spec_from_file_location('postupdate26_CPU_frozen_runner', controls.ROOT / 'benchmarks/run_one.py')
    original_runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original_runner)
    adapted = runner.adapt_updated_gate(original_runner.validate_qat_updated_policy)
    assert adapted.__name__ == 'validate_qat_updated_policy'
    results.append({'check': 'all220_PEFT_names_actual_outer_mapper_and_narrow_export_metadata_bridge',
        'status': 'pass', 'runtime_vllm_load_unverified': True})

    class GPUView:
        """CPU bytes stand in for a GPU view; no GPU claim follows."""
        def __init__(self, value):
            self.value, self.device, self.dtype, self.shape = value, SimpleNamespace(type='cuda'), value.dtype, value.shape
        def detach(self):
            return self.value

    class Buffer:
        def __init__(self, value):
            self.value = value
        def __getitem__(self, index):
            assert index == (0, 0)
            return GPUView(self.value)

    old_path, old_export, old_rank = controls.UPDATED, hook._export, hook.frozen._rank
    try:
        with tempfile.TemporaryDirectory(prefix='grpo-postupdate26-cpu-') as temporary:
            controls.UPDATED = Path(temporary)
            hook._export = {'adapter_tensor_sha256': 'CPU_fixture_only'}
            hook.frozen._rank = lambda: 0
            tensors = {}
            arrays = {}
            for target in ('q_proj', 'v_proj'):
                for letter, shape in (('A', (32, 3)), ('B', (4, 32))):
                    value = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape).to(torch.bfloat16) / 128
                    name = f'base_model.model.model.language_model.layers.0.self_attn.{target}.lora_{letter}.weight'
                    tensors[name] = value
                    arrays[(target, letter)] = value.clone() * (2 if letter == 'B' else 1)
            save_file(tensors, controls.UPDATED / 'adapter_model.safetensors')
            module = SimpleNamespace(lora_a_stacked=(Buffer(arrays['q_proj', 'A']), None, Buffer(arrays['v_proj', 'A'])),
                lora_b_stacked=(Buffer(arrays['q_proj', 'B']), None, Buffer(arrays['v_proj', 'B'])))
            manager = SimpleNamespace(lora_index_to_id=[1], _last_mapping=SimpleNamespace(index_mapping=(1,)),
                modules={'language_model.model.layers.0.self_attn.qkv_proj': module})
            live = SimpleNamespace(lora_manager=SimpleNamespace(_adapter_manager=manager, list_adapters=lambda: {1}),
                vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=SimpleNamespace(
                    text_config=SimpleNamespace(layer_types=['sliding_attention'] * 60)))))
            proof = hook.loaded_adapter_proof(live, 1)
            assert len(proof['selected_resident_adapter_tensors']) == 4
            assert proof['selected_resident_adapter_bytes_verified'] is True
            arrays['v_proj', 'B'][0, 0] += 1
            must_reject(lambda: hook.loaded_adapter_proof(live, 1))
            manager._last_mapping.index_mapping = (0,)
            must_reject(lambda: hook.loaded_adapter_proof(live, 1))
        results.append({'check': 'CPU_fixture_active_slot_A_B_scaling_bytes_and_two_tamper_rejections',
            'status': 'pass', 'actual_GPU_validation': False})
    finally:
        controls.UPDATED, hook._export, hook.frozen._rank = old_path, old_export, old_rank

    runtime = json.loads(controls.RUNTIME_CONTRACT.read_text())['runtime_contract']
    controls.require_runtime_contract(runtime, runtime)
    must_reject(lambda: controls.require_runtime_contract(runtime, {**runtime, 'kind': 'qat_recomputed_serial_update_v16'}))
    must_reject(lambda: controls.require_runtime_contract({**runtime, 'weighted_norm_count': 360}, runtime))
    must_reject(lambda: controls.require_runtime_contract({**runtime, 'unweighted_v_norm_count': 59}, runtime))
    must_reject(lambda: controls.require_runtime_contract(runtime, {**runtime, 'unweighted_v_norm_arithmetic': 'HF_pow_minus_half'}))
    must_reject(lambda: controls.require_runtime_contract(runtime, {**runtime, 'prepared_sha256': '0' * 64}))
    for key, value in {'native_base_projection_forward': 'Marlin_uint4b8_group32_BF16_fused_QKV_gate_up', 'native_base_projection_input_gradient': 'dense_effective_BF16_fixed_base_VJP', 'native_base_projection_count': 410, 'native_QKV_group_count': 60, 'native_gate_up_group_count': 60, 'native_marlin_use_fp32_reduce': True, 'native_marlin_use_atomic_add': False, 'native_gpu_cache_scope': 'one_current_layer'}.items():
        assert runtime[key] == value
        must_reject(lambda key=key: controls.require_runtime_contract({**runtime, key: 'wrong-native-contract'}, runtime))
    for key, value in {'native_cpu_cache_scope': 'one_current_layer', 'native_cpu_cache_limit_bytes': 306561024, 'eager_norm_forward': 'installed_torch_ops_C_rms_norm_BF16_optional_own_weight', 'eager_norm_count': 421, 'eager_norm_token_chunk': 1024, 'eager_norm_input_gradient': 'unchanged_previous_local_Torch_preweight_round_native_rsqrt_VJP', 'norm_GPU_cache_release_before_cat_and_VJP': True, 'mode': 'engineering_diagnostic_only', 'canonical_matched_policy_qualified': False}.items():
        assert runtime[key] == value
        must_reject(lambda key=key: controls.require_runtime_contract({**runtime, key: "wrong-literal-contract"}, runtime))
    results.append({'check': 'exact_engineering26_eager_native_runtime_and_genuine_input_bindings', 'status': 'pass'})

    old_restore = controls.RESTORE
    try:
        with tempfile.TemporaryDirectory(prefix='grpo-postupdate26-restore-') as temporary:
            controls.RESTORE = Path(temporary)
            export = {'adapter_tensor_sha256': 'fixture-adapter', 'consumed_prepared_sha256': 'fixture-input'}
            for rank in range(6):
                row = {'rank': rank, 'status': 'restore_only_full_genuine_segment_complete',
                    'optimizer_steps': 0, 'updates_completed_unchanged': 1, 'CPU_CUDA_RNG_exact': True,
                    'exported_vs_restored_scores_exact': True, 'adapter_sha256': export['adapter_tensor_sha256'],
                    'consumed_prepared_sha256': export['consumed_prepared_sha256'],
                    'optimizer_state': {'tensor_count': 3, 'optimizer_step_values': [1., 1.]}}
                (controls.RESTORE / f'rank_{rank}_result.json').write_text(json.dumps(row))
            assert len(actor.require_restored_export(export)) == 6
            path = controls.RESTORE / 'rank_5_result.json'
            row = json.loads(path.read_text())
            path.write_text(json.dumps({**row, 'adapter_sha256': 'wrong-export'}))
            must_reject(lambda: actor.require_restored_export(export))
            path.write_text(json.dumps({**row, 'optimizer_state': {'tensor_count': 3, 'optimizer_step_values': [2.]}}))
            must_reject(lambda: actor.require_restored_export(export))
            path.write_text(json.dumps({**row, 'CPU_CUDA_RNG_exact': False}))
            must_reject(lambda: actor.require_restored_export(export))
        results.append({'check': 'all_six_restore_receipts_exact_export_optimizer_step1_RNG_zero_extra_step',
            'status': 'pass', 'actual_restore_observed': False})
    finally:
        controls.RESTORE = old_restore
    assert torch.cuda.is_initialized() is False
    return {'schema_version': 1, 'kind': 'postupdate26_focused_CPU_checks_v1',
        'status': 'pass', 'checks': results, 'CUDA_initialized': False,
        'GPU_HTTP_Docker_systemd_or_lease_actions': False,
        'actual_export_sync_validation_or_quality_result': False}


if __name__ == '__main__':
    print(json.dumps(run(), indent=2), flush=True)
