"""Observe base and trained requests without changing model or sampling math."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import time

import postupdate18_controls_v1 as controls
import vllm30_v2_resident_hook_v5 as frozen
import vllm30_v2_resident_identity_32k_v1 as bounded

_before_warmup = frozen.before_request
_after_warmup = frozen.after_request_finished
_export = None


def selected_base_capture():
    """Preserve the selected-base reader, allowing an independently checked LoRA."""
    if controls.sha(bounded.__file__) != '001d9c19ce686d20eadb489288a10223bd85eb3065fc18e74a0208862ca59da8':
        raise ValueError('frozen selected resident source changed')
    source = inspect.getsource(bounded.capture_base_resident)
    original = 'if not hasattr(runner, "lora_manager") or runner.lora_manager.list_adapters():'
    if source.count(original) != 1:
        raise ValueError('selected reader loaded-adapter guard differs')
    source = source.replace(original, 'if not hasattr(runner, "lora_manager"):')
    namespace = dict(bounded.__dict__)
    exec(compile(ast.parse(source), bounded.__file__, 'exec'), namespace)
    return namespace['capture_base_resident']


_capture = selected_base_capture()


def save(path, row):
    raw = (json.dumps(row, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    with os.fdopen(descriptor, 'wb') as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())


def before_request(runner, request, native_request_id):
    if frozen.classify_request(request):
        return _before_warmup(runner, request, native_request_id)
    record = getattr(runner, '_grpo_resident_identity_v5', None)
    if (not isinstance(record, dict) or record.get('pid') != os.getpid()
            or record.get('pp_rank') != frozen._rank() or record.get('boot_id') != frozen._boot_id()
            or record.get('invocation_id') != os.environ.get('INVOCATION_ID')
            or request.req_id != native_request_id):
        raise ValueError('native request/process association differs')
    lora = request.lora_request
    if lora is not None and (lora.lora_name != controls.ALIAS or lora.lora_int_id != 1
            or Path(lora.lora_path).resolve() != controls.UPDATED.resolve()):
        raise ValueError('only exact update18 adapter request is permitted')
    ids = request.prompt_token_ids
    if not isinstance(ids, list) or not ids or any(type(value) is not int or value < 0 for value in ids):
        raise ValueError('native prompt token IDs missing')
    row = {'schema_version': 1, 'event': 'postupdate18_request_registered',
        'pid': os.getpid(), 'pp_rank': record['pp_rank'], 'boot_id': record['boot_id'],
        'time_ns': time.time_ns(), 'invocation_id': record['invocation_id'],
        'native_request_id': native_request_id, 'request_lora_id': 0 if lora is None else lora.lora_int_id,
        'request_lora_alias': None if lora is None else lora.lora_name,
        'request_lora_path': None if lora is None else str(Path(lora.lora_path).resolve()),
        'policy_version': 'base' if lora is None else controls.POLICY_VERSION,
        'prompt_token_count': len(ids),
        'prompt_sha256': hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest(),
        'resident_receipt_sha256': controls.sha(runner._grpo_resident_receipt_v5)}
    digest = hashlib.sha256(native_request_id.encode()).hexdigest()
    path = frozen._directory() / f'request-pp{record["pp_rank"]}-{os.getpid()}-{digest}.json'
    save(path, row)
    runner._grpo_postupdate18_request = row
    runner._grpo_postupdate18_request_path = str(path)
    return row


def loaded_adapter_proof(runner, adapter_id):
    """Compare q/v A and alpha-scaled B in the active GPU slot on each PP."""
    global _export
    import torch
    from safetensors import safe_open
    if _export is None:
        _export = controls.export_identity()
    manager = runner.lora_manager._adapter_manager
    if set(runner.lora_manager.list_adapters()) != {adapter_id} or adapter_id not in manager.lora_index_to_id:
        raise ValueError('requested trained adapter is not loaded in a GPU slot')
    slot = manager.lora_index_to_id.index(adapter_id)
    mapping = manager._last_mapping
    if mapping is None or not mapping.index_mapping or set(mapping.index_mapping) != {adapter_id}:
        raise ValueError('actual scheduled token mapping differs from requested adapter')
    rank = frozen._rank()
    config = runner.vllm_config.model_config.hf_config.text_config
    layer = next(i for i in range(rank * 20, (rank + 1) * 20) if config.layer_types[i] == 'sliding_attention')
    matches = [(name, module) for name, module in manager.modules.items()
        if name.endswith(f'.layers.{layer}.self_attn.qkv_proj')]
    if len(matches) != 1:
        raise ValueError('selected local qkv adapter module is ambiguous')
    module_name, module = matches[0]
    if len(module.lora_a_stacked) != 3 or len(module.lora_b_stacked) != 3:
        raise ValueError('local Q/K/V adapter slices differ')
    tensors = []
    with safe_open(controls.UPDATED / 'adapter_model.safetensors', framework='pt', device='cpu') as reader:
        for target, index in (('q_proj', 0), ('v_proj', 2)):
            for letter, buffers in (('A', module.lora_a_stacked), ('B', module.lora_b_stacked)):
                source_name = f'base_model.model.model.language_model.layers.{layer}.self_attn.{target}.lora_{letter}.weight'
                expected = reader.get_tensor(source_name)
                if letter == 'B':
                    expected = expected * 2  # installed optimize folds alpha64/rank32 into B
                actual = buffers[index][slot, 0]
                if actual.device.type != 'cuda' or actual.dtype != torch.bfloat16 or actual.shape != expected.shape:
                    raise ValueError('selected active GPU adapter shape/dtype differs')
                raw = actual.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
                expected_raw = expected.contiguous().view(torch.uint8).numpy().tobytes()
                if raw != expected_raw:
                    raise ValueError(f'active GPU adapter bytes differ: {source_name}')
                tensors.append({'source_name': source_name, 'shape': list(actual.shape),
                    'resident_sha256': hashlib.sha256(raw).hexdigest(), 'byte_equal': True,
                    'B_scaling_folded': 2 if letter == 'B' else None})
    return {'adapter_identity': _export, 'loaded_lora_adapter_ids': [adapter_id],
        'active_gpu_slot': slot, 'actual_token_mapping_adapter_id': adapter_id,
        'selected_resident_adapter_tensors': tensors, 'selected_resident_adapter_bytes_verified': True,
        'full_resident_adapter_equivalence_verified': False, 'resident_module_name': module_name}


def after_request_finished(runner, native_request_id):
    if native_request_id in getattr(runner, '_grpo_v5_warmup_pending', set()):
        return _after_warmup(runner, native_request_id)
    request = getattr(runner, '_grpo_postupdate18_request', None)
    before = runner._grpo_resident_identity_v5
    if (not isinstance(request, dict) or request.get('native_request_id') != native_request_id
            or request.get('pid') != os.getpid() or request.get('pp_rank') != frozen._rank()
            or request.get('invocation_id') != os.environ.get('INVOCATION_ID')):
        raise ValueError('completed native request association differs')
    current = _capture(runner, pp_rank=frozen._rank(), vllm_root=bounded.VLLM_ROOT)
    for key in ('checkpoint', 'selected_tensors', 'quant_samples', 'installed_source_sha256',
            'model_class', 'language_model_class', 'text_model_class', 'quant_scheme', 'quant_kernel'):
        if current[key] != before[key]:
            raise ValueError(f'selected frozen base changed: {key}')
    adapter_id = request['request_lora_id']
    if adapter_id:
        proof = loaded_adapter_proof(runner, adapter_id)
    else:
        manager = runner.lora_manager._adapter_manager
        mapping = manager._last_mapping
        if mapping is not None and any(value != 0 for value in mapping.index_mapping):
            raise ValueError('base request scheduled tokens selected an adapter')
        proof = {'actual_token_mapping_adapter_id': 0,
            'loaded_lora_adapter_ids': sorted(runner.lora_manager.list_adapters()),
            'request_lora_request_verified_none': True}
    row = {**request, 'event': 'postupdate18_native_request_finished', 'time_ns': time.time_ns(),
        'request_receipt_sha256': controls.sha(runner._grpo_postupdate18_request_path),
        'selected_base_identity_unchanged': True, 'full_resident_weight_equivalence_verified': False, **proof}
    digest = hashlib.sha256(native_request_id.encode()).hexdigest()
    save(frozen._directory() / f'post-request-pp{frozen._rank()}-{os.getpid()}-{digest}.json', row)
    return row


def install():
    frozen.capture_base_resident = bounded.capture_base_resident
    frozen.capture_after_request = bounded.capture_after_request
    frozen.before_request = before_request
    frozen.after_request_finished = after_request_finished
