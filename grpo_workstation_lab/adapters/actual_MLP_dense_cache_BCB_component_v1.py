"""Held real layer5 operands, original factory25 MLP, one-GPU B/cache/B probe."""
from contextlib import contextmanager
import gc
import mmap
from types import FunctionType, MethodType

import kv_accumulator8767_BCB_component_v1 as ownership

ROOT, LAB, shared = ownership.ROOT, ownership.LAB, ownership.shared
Path, os, time = ownership.Path, ownership.os, ownership.time
IDENT = 'MLPDENSECACHEACTUAL5090V1'
UNIT = 'grpo-lab-mlpdensecacheactual5090v1.service'
OUT = LAB / 'experiments' / IDENT
CONFIG = LAB / 'configs/actual_MLP_dense_cache_BCB_component_v1.json'
INPUTS = LAB / 'experiments/MLPDENSEACTUALCPUINPUTS1/root_actual_readonly_CPU_MLP_inputs_v1.json'
INPUTS_SHA = '0ea765190a78d610c91335501ac999e52600dcd798578315edf6415f058b3de6'
PACKED = LAB / 'experiments/RESUMBASESHARED1/shared_packed_build_v1.json'
ORDER = ('baseline_before', 'candidate', 'baseline_after')
CONTRACT = {'layer': 5, 'length': 8767, 'hidden_size': 5376, 'intermediate_size': 21504,
    'dtype': 'bfloat16', 'input_seed': 32601, 'checkpoint_chunk_rows': 1024,
    'use_reentrant': False, 'preserve_rng_state': False, 'activation_storage': 'pageable_save_on_cpu',
    'MLP_forward': 'original_factory25_actor_aligned_gelu_forward',
    'dense_VJP': 'original_full_BF16_operand_matmul', 'deterministic_algorithms': True,
    'deterministic_warn_only': False, 'bf16_reduced_precision_reduction': False,
    'CUBLAS_WORKSPACE_CONFIG': ':4096:8', 'measured_order': list(ORDER),
    'input_scope': 'Actual frozen layer5 CPU dense operands; independently seeded input and cotangent.',
    'dense_cache_cap_bytes': 693633024, 'expected_dense_copies': 3, 'expected_dense_hits': 24,
    'optimizer_steps': 0, 'full_model_loaded': False, 'LoRA_training_qualified': False}


def receipt_gate(manifest):
    shared.require(manifest['actual_dense_inputs'] == {'path': str(INPUTS), 'sha256': INPUTS_SHA}
        and shared.digest(INPUTS) == INPUTS_SHA, 'Exact ROOT actual operand receipt required')
    row = shared.read_json(INPUTS)
    shared.require(row['kind'] == 'ROOT_actual_readonly_CPU_MLP_inputs_v1'
        and row['fully_sealed_readonly_source'] is True and row['total_bytes'] == 693633024
        and set(row['copied_operands']) == {'text_model.layers.5.mlp.' + name + '.weight'
            for name in ('gate_proj', 'up_proj', 'down_proj')}, 'Only exact three actual layer5 operands allowed')
    for name, record in row['copied_operands'].items():
        projection = name.split('.')[-2]; descriptor = record['descriptor']; spec = descriptor['spec']
        shape = [5376, 21504] if projection == 'down_proj' else [21504, 5376]
        shared.require(record['bytes'] == 231211008 and descriptor['dtype'] == 'bfloat16'
            and descriptor['shape'] == shape and descriptor['stride'] == [shape[1], 1]
            and spec['stem'] == 'model.language_model.layers.5.mlp.' + projection
            and spec['shape'] == shape and spec['layer'] == 5
            and record['path'] == str(INPUTS.parent / (projection + '.bf16')),
            'Exact distinct gate/up/down descriptor required')
    ready_link = row['source_READY']; ready = shared.read_json(ready_link['path'])
    shared.require(shared.digest(ready_link['path']) == ready_link['sha256']
        and ready['owner'] == row['original_live_owner'] and ready['all_four_seals'] is True
        and ready['build_receipts']['packed']['path'] == str(PACKED)
        and shared.digest(PACKED) == ready['build_receipts']['packed']['sha256'],
        'Actual sealed source READY and original prepared-build link required')
    return row


def preflight(path):
    manifest = shared.read_json(path)
    shared.require(manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['component_contract'] == CONTRACT and manifest['optimizer_steps'] == 0
        and manifest['optimizer_admission'] is False and manifest['full_model_loaded'] is False,
        'Exact actual MLP B/cache/B component scope required')
    for relative, digest in manifest['source_sha256'].items():
        shared.require(shared.digest(ROOT / relative) == digest, 'Pinned MLP source changed: ' + relative)
    shared.model_identity(ownership.RECEIPT)
    receipt = receipt_gate(manifest)
    request = manifest['resource_request']
    expected = {**shared.read_json(ownership.CONFIG)['resource_request'], 'artifact_root': str(OUT), 'ports': [29810]}
    shared.require(request == expected, 'Exact GPU5/4GiB CUDA/whole8GiB/2CPU/300s ownership required')
    argv = manifest['command']; entry = argv.index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    shared.require(argv[entry:] == [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1',
        '--nproc-per-node=1', '--max-restarts=0', '--master-addr=127.0.0.1', '--master-port=29810',
        str(Path(__file__).resolve()), '--manifest', str(OUT / 'manifest.json')]
        and 'CUDA_VISIBLE_DEVICES=5' in argv and 'CUBLAS_WORKSPACE_CONFIG=:4096:8' in argv,
        'Exact actual MLP worker command required')
    return manifest, receipt


execution_gate = FunctionType(ownership.execution_gate.__code__, {**ownership.execution_gate.__globals__,
    **globals()})
memory_snapshot = FunctionType(ownership.memory_snapshot.__code__, {**ownership.memory_snapshot.__globals__, 'OUT': OUT})
byte_compare = ownership.byte_compare


def runtime_spec(spec):
    return {**spec, **{key: tuple(spec[key]) for key in
        ('shape', 'group_shape', 'group_stems', 'output_slice', 'checkpoint_stat')}}


@contextmanager
def mapped_dense(receipt):
    import torch
    streams, mappings, tensors = [], [], {}
    try:
        for name, record in receipt['copied_operands'].items():
            shared.require(shared.digest(record['path']) == record['sha256'], 'Actual dense input bytes changed')
            stream = open(record['path'], 'rb'); streams.append(stream)
            shared.require(os.fstat(stream.fileno()).st_size == record['bytes'], 'Actual dense file size changed')
            mapping = mmap.mmap(stream.fileno(), record['bytes'], access=mmap.ACCESS_READ); mappings.append(mapping)
            tensors[name.split('.')[-2]] = torch.frombuffer(mapping, dtype=torch.bfloat16).reshape(record['descriptor']['shape'])
        yield tensors
        shared.require(all(shared.tensor_sha(tensors[name.split('.')[-2]]) == record['sha256']
            for name, record in receipt['copied_operands'].items()), 'Frozen actual CPU operands changed')
    finally:
        tensors.clear(); gc.collect()
        for mapping in mappings: mapping.close()
        for stream in streams: stream.close()


def build_mlp(config, dense, specs, vjp, prepared):
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP
    from qat_actor_aligned_gelu_mlp_v1 import actor_aligned_gelu_forward
    from qat_recomputed_mlp_policy_v1 import RecomputedMLP
    import qat_actor_native_marlin_linear_v4 as native
    with torch.device('meta'):
        original = Gemma4TextMLP(config, 5)
    for name in ('gate_proj', 'up_proj', 'down_proj'):
        linear = getattr(original, name)
        linear.weight = torch.nn.Parameter(dense[name], requires_grad=False)
        linear._actor_native_marlin_spec = specs[name]
        forward = FunctionType(native._native_linear_forward.__code__, {**native.__dict__,
            'native_marlin_fixed_base': lambda x, w, s: vjp.apply(x, w, s, prepared)})
        linear.forward = MethodType(forward, linear)
    module = RecomputedMLP(original)
    module._original_forward = actor_aligned_gelu_forward
    return module


def measured(module, input_cpu, cotangent_cpu, device):
    import torch
    shared.require(torch.are_deterministic_algorithms_enabled()
        and not torch.is_deterministic_algorithms_warn_only_enabled()
        and torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is False,
        'Strict COMMON and original BF16 reduction controls required')
    x = input_cpu.to(device).requires_grad_(); dy = cotangent_cpu.to(device)
    torch.cuda.synchronize(device); torch.cuda.reset_peak_memory_stats(device)
    started = time.monotonic()
    with torch.autograd.graph.save_on_cpu(pin_memory=False):
        value = module(x)
    torch.cuda.synchronize(device); forward_end = time.monotonic()
    value.backward(dy); torch.cuda.synchronize(device); backward_end = time.monotonic()
    shared.require(tuple(value.shape) == tuple(x.shape) == tuple(x.grad.shape)
        and value.dtype == x.grad.dtype == torch.bfloat16
        and torch.isfinite(value).all().item() and torch.isfinite(x.grad).all().item()
        and all(parameter.grad is None for parameter in module.parameters()), 'Full finite FW/inputVJP/frozen operands required')
    result = {'forward': value.detach().cpu().contiguous(), 'input_gradient': x.grad.detach().cpu().contiguous()}
    return result, {'forward_seconds': forward_end - started, 'backward_seconds': backward_end - forward_end,
        'total_seconds': backward_end - started, 'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
        'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot()}


def measured_phase(module, input_cpu, cotangent_cpu, device, cache):
    import qat_actor_native_marlin_linear_v4 as native
    try:
        values, timing = measured(module, input_cpu, cotangent_cpu, device)
        shared.require(max(timing['peak_allocated_bytes'], timing['peak_reserved_bytes']) <= 4 * 2**30,
            'Actual CUDA peak exceeded4GiB')
        return values, timing, cache.readout()
    finally:
        cache.clear(); native.clear_native_marlin_caches()


def run_component(path):
    manifest, receipt = execution_gate(path)
    import torch
    from transformers import Gemma4TextConfig
    from safetensors.torch import save_file
    import qat_load_probe as identities
    import qat_actor_native_marlin_linear_v4 as native
    import qat_native_marlin_shared_host_dense_vjp_v1 as baseline
    import qat_native_marlin_shared_host_mlp_dense_cache_v1 as candidate
    from qat_bf16_reduction_scope_v1 import full_precision_bf16_reduction
    shared.require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
        and int(os.environ['LOCAL_RANK']) == 0 and torch.cuda.device_count() == 1, 'One actual GPU5 rank required')
    torch.cuda.set_device(0); device = torch.device('cuda', 0)
    expected = (identities.EXPECTED_GPUS[5],)
    assertion = FunctionType(identities.assert_rank_gpu_identity.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected})
    identity = FunctionType(identities.verify_rank_gpu.__code__, {**identities.__dict__, 'EXPECTED_GPUS': expected,
        'assert_rank_gpu_identity': assertion})(0)
    metadata = {**identity, 'rank': 0, 'worker_pid': os.getpid(), 'worker_start_ticks':
        int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]), 'invocation_id': os.environ['INVOCATION_ID'],
        'manifest_sha256': shared.digest(path), 'source_sha256': manifest['source_sha256'], 'contract': CONTRACT, 'optimizer_steps': 0}
    shared.new_json(OUT / 'rank_0_started.json', metadata)
    native.clear_native_marlin_caches()
    cache = candidate.MLPDenseCache(INPUTS_SHA); prepared_pairs = {}; saved, runs = {}, {}
    setup_started = time.monotonic()
    try:
        config = Gemma4TextConfig(**shared.read_json(shared.BASE / 'config.json')['text_config'])
        specs = {name.split('.')[-2]: runtime_spec(record['descriptor']['spec'])
            for name, record in receipt['copied_operands'].items()}
        packed_hashes = shared.read_json(PACKED)['raw_hashes']['tensor_sha256']
        for name in ('gate_proj', 'down_proj'):
            spec = specs[name]; native._native_prepared(spec, device)
            key = (spec['path'], spec['group_stems'], spec['group_shape'])
            pair = native._CPU_CACHE[key]; label = '|'.join(spec['group_stems'])
            shared.require(all(shared.tensor_sha(value) == packed_hashes[label + '::' + kind]
                for value, kind in zip(pair, ('q', 'scales'))), 'Original prepared group bytes differ from actual sealed build')
            prepared_pairs[spec['group_stems']] = pair
        native.clear_native_marlin_caches()
        prepared = lambda spec: prepared_pairs[spec['group_stems']]
        generator = torch.Generator(device='cpu').manual_seed(CONTRACT['input_seed'])
        x = (torch.randn((1, 8767, 5376), generator=generator) / 16).to(torch.bfloat16)
        dy = (torch.randn((1, 8767, 5376), generator=generator) / 128).to(torch.bfloat16)
        hashes = {'inputs': shared.tensor_sha(x), 'cotangent': shared.tensor_sha(dy)}
        with mapped_dense(receipt) as dense, full_precision_bf16_reduction():
            setup = {'seconds': time.monotonic() - setup_started,
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device), 'actual_owned_memory': memory_snapshot(),
                'prepared_scope': 'Two original layer5 CPU prepared groups held identically through all three phases; component only'}
            shared.require(max(setup['peak_allocated_bytes'], setup['peak_reserved_bytes']) <= 4 * 2**30,
                'Actual preparation CUDA peak exceeded4GiB')
            for name, vjp in zip(ORDER, (baseline.SharedHostDenseNativeMarlinVJP,
                    candidate.make_mlp_cached_native_vjp(cache), baseline.SharedHostDenseNativeMarlinVJP)):
                native.clear_native_marlin_caches()
                module = build_mlp(config, dense, specs, vjp, prepared)
                try:
                    shared.require(hashes == {'inputs': shared.tensor_sha(x), 'cotangent': shared.tensor_sha(dy)}, 'Shared seeded input/cotangent changed')
                    saved[name], timing, readout = measured_phase(module, x, dy, device, cache)
                    if name != 'candidate': readout = None
                finally:
                    cache.clear(); native.clear_native_marlin_caches(); del module; gc.collect()
                shared.require(cache.empty() and not native._CPU_CACHE and not native._GPU_CACHE, 'Caller must clear dense and native caches after every phase')
                if name == 'candidate':
                    shared.require(readout['copy_calls'] == 3 and readout['hits'] == 24
                        and readout['copied_operand_bytes'] == readout['peak_retained_bytes'] == 693633024,
                        'Exact three actual operands/27 VJP calls required')
                target = OUT / (name + '.safetensors'); shared.require(not target.exists(), 'Create-only raw FW/inputVJP required')
                save_file(saved[name], str(target))
                runs[name] = {'timing': timing, 'cache_before_clear': readout, 'cache_empty_after_clear': cache.empty(),
                    'raw_tensors': {'path': str(target), 'sha256': shared.digest(target)},
                    'tensor_sha256': {key: shared.tensor_sha(value) for key, value in saved[name].items()}}
                shared.new_json(OUT / (name + '_phase.json'), {**metadata, 'phase': name, 'input_sha256': hashes, **runs[name]})
        checks = {name: {label: byte_compare(saved['baseline_before'][label], value)
            for label, value in saved[name].items()} for name in ('candidate', 'baseline_after')}
        passed = all(test['exact_equal'] and test['raw_bytes_exact'] for rows in checks.values() for test in rows.values())
        shared.new_json(OUT / 'rank_0_result.json', {**metadata, 'status': 'strict_component_pass' if passed else 'strict_component_failed',
            'strict_component_pass': passed, 'input_sha256': hashes, 'setup': setup, 'runs': runs, 'checks': checks,
            'actual_owned_memory': memory_snapshot(), 'whole_model_or_policy_qualified': False,
            'end_to_end_50_percent_less_elapsed_verified': False})
    except Exception:
        shared.new_json(OUT / 'rank_0_failed.json', {**metadata, 'traceback': ownership.previous.traceback.format_exc()})
        raise
    finally:
        cache.clear(); native.clear_native_marlin_caches(); prepared_pairs.clear()


run = FunctionType(ownership.control.run.__code__, {**ownership.control.__dict__, '_run': run_component})

if __name__ == '__main__':
    parser = ownership.previous.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True); run(parser.parse_args().manifest)
