"""One real PP1 worker, all60 geometry and the original three selected ranges."""
import ast
import copy
import inspect
from pathlib import Path
from types import FunctionType, SimpleNamespace

import vllm30_v2_resident_identity_32k_v1 as previous
import native_current_head_adapter_resident_v1 as updated
import native_current_head_adapter_contract_v1 as contract
from single5090_native_policy_geometry_v1 import GEOMETRY, validate_resident

VLLM_ROOT, ResidentGuardError = previous.VLLM_ROOT, previous.ResidentGuardError


def _derive(function, substitutions, namespace, extra_parameters=()):
    """Retain frozen byte/math checks; each geometry edit has exactly one origin."""
    text = inspect.getsource(function)
    for old, new in substitutions:
        if text.count(old) != 1:
            raise ValueError('Frozen PP3 source boundary changed: ' + old)
        text = text.replace(old, new, 1)
    tree = ast.parse(text)
    for parameter in extra_parameters:
        tree.body[0].args.kwonlyargs.append(ast.arg(arg=parameter))
        tree.body[0].args.kw_defaults.append(None)
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), namespace)
    return namespace[function.__name__]


_reader = _derive(previous.capture_base_resident, (
    ('cfg.parallel_config.pipeline_parallel_size != 3', 'cfg.parallel_config.pipeline_parallel_size != 1'),
    ('if pp_rank not in (0, 1, 2) or (text_model.start_layer, text_model.end_layer) != (\n            20 * pp_rank, 20 * (pp_rank + 1)):',
        'if pp_rank != 0 or (text_model.start_layer, text_model.end_layer) != (0, 60):'),
    ('layer_index = text_model.start_layer', 'layer_index = selected_layer'),
    ('if not hasattr(runner, "lora_manager") or runner.lora_manager.list_adapters():',
        'if not hasattr(runner, "lora_manager") or (runner.lora_manager.list_adapters() and not allow_loaded_adapter):'),
), dict(previous.__dict__), ('selected_layer', 'allow_loaded_adapter'))


def full_layer_identity(runner, require_cuda=True):
    import torch
    text = runner.model.language_model.model
    if (text.start_layer, text.end_layer, len(text.layers)) != (0, 60, 60):
        raise ValueError('One PP1 worker must hold all60 layers')
    if require_cuda and (torch.cuda.device_count() != 1 or torch.cuda.current_device() != 0):
        raise ValueError('One visible actual CUDA device required')
    rows = []
    for index, layer in enumerate(text.layers):
        previous._require_class('all60_decoder_class', layer, 'vllm.model_executor.models.gemma4.Gemma4DecoderLayer')
        if layer.layer_idx != index:
            raise ValueError('All60 actual decoder index differs')
        norm = layer.input_layernorm.weight
        if norm.dtype != torch.bfloat16 or tuple(norm.shape) != (5376,) or (require_cuda and norm.device.type != 'cuda'):
            raise ValueError('All60 live BF16 decoder identity differs')
        rows.append({'layer_index': index, 'actual_layer_idx': layer.layer_idx, 'class': previous._class(layer),
            'norm_dtype': str(norm.dtype), 'norm_shape': list(norm.shape), 'norm_device': str(norm.device)})
    return rows


def capture_base_resident(runner, *, pp_rank, vllm_root, require_cuda=True, allow_loaded_adapter=False):
    layers = full_layer_identity(runner, require_cuda)
    selected = [_reader(runner, pp_rank=pp_rank, vllm_root=vllm_root, require_cuda=require_cuda,
        selected_layer=index, allow_loaded_adapter=allow_loaded_adapter) for index in (0, 20, 40)]
    row = {**selected[0], 'native_policy_geometry': copy.deepcopy(GEOMETRY), 'full60_layer_identity': layers,
        'selected_tensors': [tensor for part in selected for tensor in part['selected_tensors']],
        'quant_samples': {str(index): part['quant_samples'] for index, part in zip((0, 20, 40), selected, strict=True)}}
    validate_resident(row, require_cuda=require_cuda)
    return row


def capture_after_request(runner, *, pp_rank, before, vllm_root, require_cuda=True):
    now = capture_base_resident(runner, pp_rank=pp_rank, vllm_root=vllm_root, require_cuda=require_cuda)
    for key in before:
        if key not in ('pid', 'time_ns', 'boot_id') and now[key] != before[key]:
            raise ValueError('PP1 post-request resident identity differs: ' + key)
    return {'selected_tensors': now['selected_tensors'], 'quant_samples': now['quant_samples'],
        'selected_base_identity_unchanged': True, 'all60_layer_identity_unchanged': True}


# The unchanged updated request guard and its actual GPU-slot reader get their
# own namespace. The frozen PP3 module and its public callbacks remain intact.
_namespace = dict(updated.__dict__)
for _name, _value in updated.__dict__.items():
    if isinstance(_value, FunctionType) and _value.__globals__ is updated.__dict__:
        _bound = FunctionType(_value.__code__, _namespace, _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        _namespace[_name] = _bound
_namespace['_capture'] = lambda runner, **kwargs: capture_base_resident(runner, allow_loaded_adapter=True, **kwargs)
_selected_adapter = _derive(updated._previous_resident.loaded_adapter_proof, (
    ("layer = next(i for i in range(rank * 20, (rank + 1) * 20) if config.layer_types[i] == 'sliding_attention')",
        "layer = selected_layer\n    if rank != 0 or selected_layer not in (0, 20, 40) or config.layer_types[layer] != 'sliding_attention':\n        raise ValueError('Actual PP1 selected adapter geometry differs')"),
    ("'B_scaling_folded': 2 if letter == 'B' else None}",
        "'B_scaling_folded': 2 if letter == 'B' else None, 'nonzero_elements': int(torch.count_nonzero(actual).item())}"),
), _namespace, ('selected_layer',))


def loaded_adapter_proof(runner, adapter_id):
    proofs = [_selected_adapter(runner, adapter_id, selected_layer=layer) for layer in (0, 20, 40)]
    for proof in proofs[1:]:
        if any(proof[key] != proofs[0][key] for key in ('adapter_identity', 'active_gpu_slot', 'actual_token_mapping_adapter_id',
            'loaded_lora_adapter_ids', 'selected_resident_adapter_bytes_verified')):
            raise ValueError('PP1 selected adapter ranges use different actual slots or exports')
    return {**proofs[0], 'selected_adapter_layers': [0, 20, 40],
        'selected_resident_adapter_modules': [proof['resident_module_name'] for proof in proofs],
        'selected_resident_adapter_tensors': [row for proof in proofs for row in proof['selected_resident_adapter_tensors']]}


_namespace['loaded_adapter_proof'] = loaded_adapter_proof
_updated_after = _derive(updated._previous_resident.after_request_finished, (
    ("'model_class', 'language_model_class', 'text_model_class', 'quant_scheme', 'quant_kernel'):",
        "'model_class', 'language_model_class', 'text_model_class', 'quant_scheme', 'quant_kernel',\n            'native_policy_geometry', 'full60_layer_identity', 'pp_layers'):"),
    ("'selected_base_identity_unchanged': True, 'full_resident_weight_equivalence_verified': False, **proof}",
        "'selected_base_identity_unchanged': True, 'all60_layer_identity_unchanged': True,\n        'full_resident_weight_equivalence_verified': False, **proof}"),
), _namespace)


def before_updated_request(runner, request, native):
    contract.require_immutable_export(_namespace['_export'])
    return _namespace['_original_before'](runner, request, native)


def after_updated_request(runner, native):
    contract.require_immutable_export(_namespace['_export'])
    row = _updated_after(runner, native)
    contract.require_immutable_export(_namespace['_export'])
    return row


def install(updated_policy=False):
    import vllm30_v2_resident_hook_v5 as hook
    hook.capture_base_resident = capture_base_resident
    hook.capture_after_request = capture_after_request
    hook.ResidentGuardError = ResidentGuardError
    if updated_policy:
        manifest, _ = contract.admission(__file__)
        export = contract.export_identity(manifest)
        cfg = manifest['current_head_capture']
        _namespace['_export'] = export
        _namespace['controls'] = SimpleNamespace(ROOT=contract.source.ROOT, MODEL=contract.source.MODEL,
            ALIAS=cfg['policy_alias'], UPDATED=Path(cfg['adapter_directory']), POLICY_VERSION=cfg['policy_version'],
            sha=contract.source.sha, export_identity=lambda: export)
        hook.before_request, hook.after_request_finished = before_updated_request, after_updated_request
