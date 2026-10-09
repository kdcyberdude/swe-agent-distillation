"""Native frozen-base BF16 forward/VJP with one-layer CPU and GPU caches.

Finite-precision derivative identity and complete actor projection equivalence
are unqualified: fused N matches, but existing 1024-chunk/full-row M is preserved.
CPU and GPU packed caches hold only the currently accessed layer and never
enter the autograd context.
"""
import json
from pathlib import Path
import struct
from types import MethodType
import weakref

import torch

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
CPU_LIMIT_BYTES = 306561024
GPU_LAYER_LIMIT_BYTES = 306561024
_CPU_CACHE = {}
_GPU_CACHE = {}
_CPU_PREPARED_MIRROR_ENABLED = True
_NO_CPU_MIRROR_DEVICE = None
_CPU_INPUT_LAYOUT_CACHE_ENABLED = False
_CPU_INPUT_LAYOUT_CACHE = {}
_CPU_INPUT_LAYOUT_LAYER = None
_GPU_GATE_UP_OUTPUT_REUSE_ENABLED = False
_GPU_GATE_UP_OUTPUT_CELL = None
GPU_GATE_UP_OUTPUT_LIMIT_BYTES = 1024 * 43008 * 2
_METRICS = {'CPU_prepared_bytes': 0, 'CPU_peak_prepared_bytes': 0,
    'GPU_current_layer_bytes': 0, 'GPU_peak_layer_bytes': 0,
    'GPU_layer_transitions': 0, 'CPU_layer_evictions': 0, 'native_forward_calls': 0, 'native_repack_calls': 0,
    'CPU_input_layout_bytes': 0, 'CPU_input_peak_layout_bytes': 0,
    'CPU_input_layout_hits': 0, 'CPU_input_layout_misses': 0, 'CPU_input_layer_evictions': 0,
    'GPU_gate_up_output_hits': 0, 'GPU_gate_up_output_bytes': 0, 'GPU_gate_up_output_peak_bytes': 0}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def checkpoint_stat(path):
    s = Path(path).stat()
    return (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns)


def checkpoint_header(path):
    with Path(path).open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        return json.loads(stream.read(size))


def disable_native_marlin_cpu_mirror():
    """Opt in before native preparation; original mirror remains the default."""
    global _CPU_PREPARED_MIRROR_ENABLED
    require(not _CPU_CACHE and not _GPU_CACHE and _NO_CPU_MIRROR_DEVICE is None
        and _METRICS['native_forward_calls'] == 0, 'CPU mirror mode must be selected before native use')
    _CPU_PREPARED_MIRROR_ENABLED = False


def enable_native_marlin_cpu_input_layout_cache():
    """Opt in before native use; retain original host inputs only in gpu_only mode."""
    global _CPU_INPUT_LAYOUT_CACHE_ENABLED
    require(not _CPU_PREPARED_MIRROR_ENABLED and not _CPU_CACHE and not _GPU_CACHE
        and not _CPU_INPUT_LAYOUT_CACHE and _CPU_INPUT_LAYOUT_LAYER is None
        and _NO_CPU_MIRROR_DEVICE is None and _METRICS['native_forward_calls'] == 0,
        'CPU input layout cache requires gpu_only mode selected before native use')
    _CPU_INPUT_LAYOUT_CACHE_ENABLED = True


def enable_native_marlin_gate_up_output_reuse():
    """Opt in before native use; one adjacent gate/up pair in gpu_only mode."""
    global _GPU_GATE_UP_OUTPUT_REUSE_ENABLED
    require(not _CPU_PREPARED_MIRROR_ENABLED and _METRICS['native_forward_calls'] == 0
        and _GPU_GATE_UP_OUTPUT_CELL is None, 'Gate/up output reuse must precede native use in gpu_only mode')
    _GPU_GATE_UP_OUTPUT_REUSE_ENABLED = True


def _clear_gate_up_output_cell():
    global _GPU_GATE_UP_OUTPUT_CELL
    _GPU_GATE_UP_OUTPUT_CELL = None
    _METRICS['GPU_gate_up_output_bytes'] = 0


def _gate_up_output_key(inputs, spec, q, scales):
    group = tuple(spec['group_stems'])
    if (tuple(spec['group_shape']) != (43008, 5376) or len(group) != 2
            or not group[0].endswith('.mlp.gate_proj') or not group[1].endswith('.mlp.up_proj')
            or spec['stem'] not in group or not 2 <= inputs.numel() // 5376 <= 1024):
        return None
    return (spec['path'], spec['checkpoint_stat'], spec['layer'], group, tuple(spec['group_shape']),
        inputs.device, inputs.dtype, tuple(inputs.shape), tuple(inputs.stride()), inputs.storage_offset(),
        inputs.untyped_storage()._cdata, inputs.untyped_storage().data_ptr(), inputs._version,
        tuple((t.untyped_storage()._cdata, t.untyped_storage().data_ptr(), t._version) for t in (q, scales)),
        torch.cuda.current_stream(inputs.device).cuda_stream if inputs.is_cuda else None)


def _take_gate_up_output(inputs, spec, key):
    cell = _GPU_GATE_UP_OUTPUT_CELL
    _clear_gate_up_output_cell()  # Exactly one consumer opportunity, never model-wide retention.
    if (cell is not None and key is not None and spec['stem'].endswith('.mlp.up_proj')
            and tuple(spec['output_slice']) == (21504, 43008)
            and cell['input_ref']() is inputs and cell['key'] == key
            and cell['input_pin']._version == inputs._version):
        _METRICS['GPU_gate_up_output_hits'] += 1
        return cell['output']
    return None


def _publish_gate_up_output(inputs, spec, key, value):
    global _GPU_GATE_UP_OUTPUT_CELL
    if key is None or not spec['stem'].endswith('.mlp.gate_proj') or tuple(spec['output_slice']) != (0, 21504):
        return
    output_bytes = inputs.numel() // 5376 * 21504 * 2
    input_storage_bytes = inputs.untyped_storage().nbytes()
    # Include the entire pinned parent storage, including a long-context input view.
    if output_bytes + input_storage_bytes > GPU_GATE_UP_OUTPUT_LIMIT_BYTES:
        return
    require(value.grad_fn is None and not value.requires_grad, 'Raw native output must stay outside autograd')
    output = value[..., 21504:43008].contiguous().detach()
    require(output.untyped_storage().nbytes() == output_bytes and output.grad_fn is None,
        'Only the consumed up half may be retained')
    _GPU_GATE_UP_OUTPUT_CELL = {'key': key, 'input_ref': weakref.ref(inputs),
        'input_pin': inputs.detach(), 'output': output}
    size = output_bytes + input_storage_bytes
    _METRICS['GPU_gate_up_output_bytes'] = size
    _METRICS['GPU_gate_up_output_peak_bytes'] = max(_METRICS['GPU_gate_up_output_peak_bytes'], size)


def cache_readout():
    return {**_METRICS, 'CPU_projection_entries': len(_CPU_CACHE),
        'GPU_active_layers': {str(device): cache['layer'] for device, cache in _GPU_CACHE.items()},
        'GPU_projection_entries': sum(len(cache['items']) for cache in _GPU_CACHE.values()),
        'CPU_limit_bytes': CPU_LIMIT_BYTES, 'GPU_layer_limit_bytes': GPU_LAYER_LIMIT_BYTES,
        'CPU_cache_scope': 'one_current_layer',
        'CPU_prepared_mirror_enabled': _CPU_PREPARED_MIRROR_ENABLED,
        'no_CPU_mirror_device_index': _NO_CPU_MIRROR_DEVICE,
        'CPU_input_layout_cache_enabled': _CPU_INPUT_LAYOUT_CACHE_ENABLED,
        'CPU_input_layout_scope': 'one_current_layer',
        'CPU_input_layout_layer': _CPU_INPUT_LAYOUT_LAYER,
        'CPU_input_layout_entries': len(_CPU_INPUT_LAYOUT_CACHE),
        'GPU_gate_up_output_reuse_enabled': _GPU_GATE_UP_OUTPUT_REUSE_ENABLED,
        'GPU_gate_up_output_limit_bytes': GPU_GATE_UP_OUTPUT_LIMIT_BYTES}


def clear_native_marlin_gpu_cache():
    _clear_gate_up_output_cell()
    _GPU_CACHE.clear()
    _METRICS['GPU_current_layer_bytes'] = 0


def clear_native_marlin_caches():
    global _CPU_INPUT_LAYOUT_LAYER
    clear_native_marlin_gpu_cache()
    _CPU_CACHE.clear()
    _CPU_INPUT_LAYOUT_CACHE.clear()
    _CPU_INPUT_LAYOUT_LAYER = None
    _METRICS.update({key: 0 for key in _METRICS})


def _current_layer(device, layer):
    cache = _GPU_CACHE.get(device)
    if cache is None or cache['layer'] != layer:
        if _CPU_CACHE:
            _CPU_CACHE.clear()
            _METRICS['CPU_prepared_bytes'] = 0
            _METRICS['CPU_layer_evictions'] += 1
        if cache is not None:
            _METRICS['GPU_layer_transitions'] += 1
        _GPU_CACHE[device] = cache = {'layer': layer, 'items': {}, 'bytes': 0}
    _METRICS['GPU_current_layer_bytes'] = sum(value['bytes'] for value in _GPU_CACHE.values())
    return cache


def _cache_current_layer(device, layer, key, prepared):
    """Retain only one layer per device; prepared contains no dense/activation."""
    cache = _current_layer(device, layer)
    if key not in cache['items']:
        size = sum(value.numel() * value.element_size() for value in prepared)
        require(cache['bytes'] + size <= GPU_LAYER_LIMIT_BYTES, 'Native current-layer GPU cache bound exceeded')
        cache['items'][key] = prepared; cache['bytes'] += size
    _METRICS['GPU_current_layer_bytes'] = sum(value['bytes'] for value in _GPU_CACHE.values())
    _METRICS['GPU_peak_layer_bytes'] = max(_METRICS['GPU_peak_layer_bytes'], cache['bytes'])
    return cache['items'][key]


def make_native_marlin_spec(base, stem, shape):
    require(Path(base).resolve() == BASE.resolve(), 'Only the exact local QAT checkpoint supported')
    require(stem.startswith('model.language_model.layers.') and '.weight' not in stem,
        'Only frozen text projection checkpoint stems supported')
    n, k = shape
    require(n >= 2048 and n % 64 == 0 and k % 64 == 0, 'Exact native text projection dimensions required')
    return {'path': str(BASE / 'model.safetensors'), 'stem': stem, 'shape': (n, k),
        'group_stems': (stem,), 'group_shape': (n, k), 'output_slice': (0, n),
        'layer': int(stem.split('.')[3]), 'checkpoint_stat': checkpoint_stat(BASE / 'model.safetensors')}


def _cpu_input_layout(spec):
    """Exact checkpoint input orientation; eviction is independent of GPU releases."""
    global _CPU_INPUT_LAYOUT_LAYER
    from safetensors import safe_open
    require(checkpoint_stat(spec['path']) == spec['checkpoint_stat'], 'Immutable native checkpoint stat changed')
    if _CPU_INPUT_LAYOUT_LAYER != spec['layer']:
        if _CPU_INPUT_LAYOUT_CACHE:
            _METRICS['CPU_input_layer_evictions'] += 1
        _CPU_INPUT_LAYOUT_CACHE.clear()
        _METRICS['CPU_input_layout_bytes'] = 0
        _CPU_INPUT_LAYOUT_LAYER = spec['layer']
    key = (spec['path'], spec['group_stems'], spec['group_shape'])
    if key in _CPU_INPUT_LAYOUT_CACHE:
        _METRICS['CPU_input_layout_hits'] += 1
        return _CPU_INPUT_LAYOUT_CACHE[key]
    n, k = spec['group_shape']
    size = n * k * 9 // 16
    require(_METRICS['CPU_input_layout_bytes'] + size <= CPU_LIMIT_BYTES,
        'Exact current-layer CPU input layout cache bound exceeded')
    with safe_open(spec['path'], framework='pt', device='cpu') as reader:
        arrays = {stem: (reader.get_tensor(stem + '.weight_packed'), reader.get_tensor(stem + '.weight_scale'))
            for stem in set(spec['group_stems'])}
    q_cpu = torch.cat([arrays[stem][0] for stem in spec['group_stems']], dim=0)
    s_cpu = torch.cat([arrays[stem][1] for stem in spec['group_stems']], dim=0)
    del arrays
    require(q_cpu.dtype == torch.int32 and tuple(q_cpu.shape) == (n, k // 8)
        and s_cpu.dtype == torch.bfloat16 and tuple(s_cpu.shape) == (n, k // 32),
        'Exact immutable packed/scales shape or dtype differs')
    layouts = (q_cpu.t().contiguous(), s_cpu.t().contiguous())
    del q_cpu, s_cpu
    require(sum(value.numel() * value.element_size() for value in layouts) == size,
        'Exact CPU input layout byte count differs')
    _CPU_INPUT_LAYOUT_CACHE[key] = layouts
    _METRICS['CPU_input_layout_bytes'] += size
    _METRICS['CPU_input_peak_layout_bytes'] = max(_METRICS['CPU_input_peak_layout_bytes'],
        _METRICS['CPU_input_layout_bytes'])
    _METRICS['CPU_input_layout_misses'] += 1
    return layouts


def _native_prepared(spec, device):
    global _NO_CPU_MIRROR_DEVICE
    if not _CPU_PREPARED_MIRROR_ENABLED:
        require(device.type == 'cuda' and device.index == torch.cuda.current_device(),
            'No CPU mirror requires the current rank CUDA device')
        if _NO_CPU_MIRROR_DEVICE is None:
            _NO_CPU_MIRROR_DEVICE = device.index
        require(device.index == _NO_CPU_MIRROR_DEVICE and not _CPU_CACHE,
            'No CPU mirror supports one CUDA device per process and no prepared CPU cache')
    from safetensors import safe_open
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    require(checkpoint_stat(spec['path']) == spec['checkpoint_stat'], 'Immutable native checkpoint stat changed')
    key = (spec['path'], spec['group_stems'], spec['group_shape'])
    cache = _GPU_CACHE.get(device.index)
    if cache is not None and cache['layer'] == spec['layer'] and key in cache['items']:
        return cache['items'][key]
    del cache  # Do not keep the preceding layer alive during next-layer staging.
    # Evict the preceding layer before staging the first next-layer projection.
    _current_layer(device.index, spec['layer'])
    n, k = spec['group_shape']
    if key not in _CPU_CACHE:
        if _CPU_INPUT_LAYOUT_CACHE_ENABLED:
            q_layout, s_layout = _cpu_input_layout(spec)
            padded_n, padded_k = marlin.marlin_padded_nk(n, k, 32)
            require((padded_n, padded_k) == (n, k), 'Frozen text projection requires no native padding')
            q = ops.gptq_marlin_repack(q_layout.to(device),
                size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
            scales = marlin.marlin_permute_scales(s_layout.to(device),
                size_k=k, size_n=n, group_size=32, is_a_8bit=False)
        else:
            with safe_open(spec['path'], framework='pt', device='cpu') as reader:
                arrays = {stem: (reader.get_tensor(stem + '.weight_packed'), reader.get_tensor(stem + '.weight_scale'))
                    for stem in set(spec['group_stems'])}
            q_cpu = torch.cat([arrays[stem][0] for stem in spec['group_stems']], dim=0)
            s_cpu = torch.cat([arrays[stem][1] for stem in spec['group_stems']], dim=0)
            del arrays
            require(q_cpu.dtype == torch.int32 and tuple(q_cpu.shape) == (n, k // 8)
                and s_cpu.dtype == torch.bfloat16 and tuple(s_cpu.shape) == (n, k // 32),
                'Exact immutable packed/scales shape or dtype differs')
            padded_n, padded_k = marlin.marlin_padded_nk(n, k, 32)
            require((padded_n, padded_k) == (n, k), 'Frozen text projection requires no native padding')
            q = ops.gptq_marlin_repack(q_cpu.t().contiguous().to(device),
                size_k=k, size_n=n, num_bits=4, is_a_8bit=False)
            scales = marlin.marlin_permute_scales(s_cpu.t().contiguous().to(device),
                size_k=k, size_n=n, group_size=32, is_a_8bit=False)
            del q_cpu, s_cpu  # Original mmap views do not persist beside prepared cache.
        if _CPU_PREPARED_MIRROR_ENABLED:
            prepared_cpu = (q.cpu(), scales.cpu())
            size = sum(value.numel() * value.element_size() for value in prepared_cpu)
            require(_METRICS['CPU_prepared_bytes'] + size <= CPU_LIMIT_BYTES,
                'Exact current-layer CPU native cache bound exceeded')
            _CPU_CACHE[key] = prepared_cpu
            _METRICS['CPU_prepared_bytes'] += size
            _METRICS['CPU_peak_prepared_bytes'] = max(_METRICS['CPU_peak_prepared_bytes'], _METRICS['CPU_prepared_bytes'])
        _METRICS['native_repack_calls'] += 1
    else:
        q, scales = (value.to(device) for value in _CPU_CACHE[key])
    return _cache_current_layer(device.index, spec['layer'], key, (q, scales))


def _native_forward(inputs, spec):
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types
    require(inputs.device.type == 'cuda' and inputs.dtype == torch.bfloat16,
        'Native frozen-base forward requires actual BF16 CUDA input')
    n, k = spec['group_shape']; require(inputs.shape[-1] == k, 'Native input width differs')
    if _GPU_GATE_UP_OUTPUT_REUSE_ENABLED and (not spec['stem'].endswith('.mlp.up_proj')
            or _GPU_GATE_UP_OUTPUT_CELL is None or _GPU_GATE_UP_OUTPUT_CELL['key'][2] != spec['layer']):
        _clear_gate_up_output_cell()
    q, scales = _native_prepared(spec, inputs.device)
    require(marlin.should_use_atomic_add_reduce(inputs.numel() // k, n, k, inputs.device, inputs.dtype) is False,
        'Actual native CT text atomic_add must remain False')
    key = _gate_up_output_key(inputs, spec, q, scales) if _GPU_GATE_UP_OUTPUT_REUSE_ENABLED else None
    cached = _take_gate_up_output(inputs, spec, key) if _GPU_GATE_UP_OUTPUT_REUSE_ENABLED else None
    if cached is not None:
        return cached
    value = marlin.apply_gptq_marlin_linear(inputs, q, scales,
        marlin.marlin_make_empty(inputs.device), marlin.marlin_make_workspace_new(inputs.device),
        scalar_types.uint4b8, output_size_per_partition=n, input_size_per_partition=k,
        bias=None, use_fp32_reduce=True, input_dtype=torch.bfloat16)
    _METRICS['native_forward_calls'] += 1
    if _GPU_GATE_UP_OUTPUT_REUSE_ENABLED:
        _publish_gate_up_output(inputs, spec, key, value)
    start, stop = spec['output_slice']
    return value[..., start:stop].contiguous()


class NativeMarlinFixedBase(torch.autograd.Function):
    @staticmethod
    def forward(ctx, inputs, dense_weight, spec):
        require(not dense_weight.requires_grad and dense_weight.dtype == torch.bfloat16
            and inputs.dtype == torch.bfloat16 and tuple(dense_weight.shape) == tuple(spec['shape']),
            'Exact frozen effective BF16 base required')
        if ctx.needs_input_grad[0]: ctx.save_for_backward(dense_weight)
        return _native_forward(inputs, spec)  # Direct native output; no BF16 add/sub proxy.

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.needs_input_grad[0]: return None, None, None
        (weight,) = ctx.saved_tensors
        require(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
            'Dense BF16 input VJP requires the frozen False reduction control')
        grad_input = grad_output.reshape(-1, weight.shape[0]).matmul(weight)
        return grad_input.reshape(*grad_output.shape[:-1], weight.shape[1]), None, None


def native_marlin_fixed_base(inputs, dense_weight, spec):
    return NativeMarlinFixedBase.apply(inputs, dense_weight, spec)


def _native_linear_forward(self, inputs):
    require(self.bias is None, 'Frozen native text projections require no bias')
    return native_marlin_fixed_base(inputs, self.weight, self._actor_native_marlin_spec)


def select_native_marlin_base(policy, base):
    require(all(p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()),
        'Native selector is meta-only and must precede FSDP')
    require(Path(base).resolve() == BASE.resolve(), 'Only the exact local checkpoint supported')
    config = json.loads((BASE / 'config.json').read_text())
    weights = config['quantization_config']['config_groups']['group_0']['weights']
    require(weights['num_bits'] == 4 and weights['group_size'] == 32 and weights['symmetric'] is True,
        'Only the actual symmetric group32 checkpoint supported')
    text = config['text_config']
    require(all(text[key] == value for key, value in {'num_hidden_layers': 60, 'hidden_size': 5376,
        'intermediate_size': 21504, 'num_attention_heads': 32, 'num_key_value_heads': 16,
        'num_global_key_value_heads': 4, 'head_dim': 256, 'global_head_dim': 512,
        'num_kv_shared_layers': 0, 'attention_k_eq_v': True}.items()), 'Exact actor fused topology required')
    keys = tuple(policy.state_dict()); parameters = {name: id(p) for name, p in policy.named_parameters()}
    modules = {name: id(module) for name, module in policy.named_modules()}
    header = checkpoint_header(BASE / 'model.safetensors'); selected = []
    for name, module in policy.named_modules():
        if not name.startswith('text_model.layers.') or type(module) is not torch.nn.Linear or module.weight.requires_grad:
            continue
        stem = 'model.language_model.' + name.removeprefix('text_model.').removesuffix('.base_layer')
        require(stem + '.weight_packed' in header and module.bias is None, 'Exact frozen checkpoint projection missing: ' + name)
        n, k = module.weight.shape
        require(header[stem + '.weight_packed']['shape'] == [n, k // 8]
            and header[stem + '.weight_scale']['shape'] == [n, k // 32]
            and header[stem + '.weight_scale']['dtype'] == 'BF16', 'Checkpoint native dimensions/scales differ: ' + name)
        selected.append((module, make_native_marlin_spec(base, stem, (n, k))))
    require(len(selected) == 410, 'Exactly410 existing frozen text linear projections required')
    for module, spec in selected:
        prefix = 'model.language_model.layers.' + str(spec['layer'])
        stem = spec['stem']
        if stem.endswith(('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj')):
            q, k, v = (prefix + '.self_attn.' + name for name in ('q_proj', 'k_proj', 'v_proj'))
            v_source = v if v + '.weight_packed' in header else k
            group = (q, k, v_source)
            counts = [header[source + '.weight_packed']['shape'][0] for source in group]
            offset = (0 if stem == q else counts[0] if stem == k else counts[0] + counts[1])
            spec.update(group_stems=group, group_shape=(sum(counts), spec['shape'][1]),
                output_slice=(offset, offset + spec['shape'][0]))
        elif stem.endswith(('mlp.gate_proj', 'mlp.up_proj')):
            gate, up = prefix + '.mlp.gate_proj', prefix + '.mlp.up_proj'
            count = header[gate + '.weight_packed']['shape'][0]
            offset = 0 if stem == gate else count
            spec.update(group_stems=(gate, up), group_shape=(2 * count, spec['shape'][1]),
                output_slice=(offset, offset + count))
    groups = {spec['group_stems']: spec for _, spec in selected}
    by_layer = {i: 0 for i in range(60)}
    for spec in groups.values():
        size = spec['group_shape'][0] * spec['group_shape'][1] * 9 // 16
        by_layer[spec['layer']] += size
    require(len(groups) == 240 and sum(by_layer.values()) == 16535715840
        and max(by_layer.values()) == CPU_LIMIT_BYTES
        and max(by_layer.values()) == GPU_LAYER_LIMIT_BYTES, 'Exact fused-group cache byte bound differs')
    for module, spec in selected:
        module._actor_native_marlin_spec = spec
        module.forward = MethodType(_native_linear_forward, module)
    require(keys == tuple(policy.state_dict()) and parameters == {name: id(p) for name, p in policy.named_parameters()}
        and modules == {name: id(module) for name, module in policy.named_modules()}, 'Native selector changed module/parameter/key identities')
    return policy
