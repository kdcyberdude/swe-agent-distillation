"""Default-off actual CUDA W4 Marlin forward/resident BF16 VJP screen.

Original checkpoint packed QKV, controlled BF16 X/G only. No model, framework or CUDA access until a
separately root-issued, source-pinned owner permit passes the stdlib gate.
"""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import struct
import time

HERE = Path(__file__).resolve().parent
PREFIX = 'grpo31-astra-native-cycle-resume-20261011-'
OPERATION = HERE / (PREFIX + 'resident-vjp-v1.py')
INVERSE = HERE / (PREFIX + 'original-weight-operation-prep-v1.py')
CHECKPOINT = HERE.parents[2] / 'models/gemma-4-31b-it-qat-w4a16-ct/model.safetensors'
OPERATION_SHA = 'c7b3a7cafd6ae7ecbed35cc2105ebdf51d06e2f08df25184f5ef07b945a67b05'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def process_identity(pid):
    root = Path('/proc') / str(pid)
    fields = (root / 'stat').read_text().rsplit(')', 1)[1].split()
    return {'pid': pid, 'start_ticks': int(fields[19]),
            'cgroup': (root / 'cgroup').read_text(),
            'boot_id': Path('/proc/sys/kernel/random/boot_id').read_text().strip()}


def admit(args):
    require(args.permit and args.permit_sha256 and args.output, 'Explicit root permit/hash/output required')
    path = Path(args.permit)
    require(path.is_absolute() and path.resolve() == path and 0 < path.stat().st_size <= 65536,
            'Canonical bounded root permit')
    require(sha(path) == args.permit_sha256, 'Permit bytes changed')
    permit = json.loads(path.read_text())
    require(permit['schema'] == 'grpo31_original_weight_operation_root_permit_v1'
            and permit['execution_admitted'] is True and permit['original_weight_only'] is True,
            'Separately reviewed operation-only root authority')
    require(permit['parent_identity'] == process_identity(os.getppid()), 'Exact live root-owned parent')
    require(permit['worker_cgroup'] == process_identity(os.getpid())['cgroup'], 'Exact worker cgroup')
    require(permit['expires_unix'] > time.time() and permit['expires_unix'] - time.time() <= 300,
            'Fresh bounded authority')
    require(permit['physical_gpu'] in (0, 1, 5) and permit['gpu_uuid'].startswith('GPU-')
            and os.environ.get('CUDA_VISIBLE_DEVICES') == permit['gpu_uuid'], 'One root-leased5090 UUID; GPU6 excluded')
    require(len(os.sched_getaffinity(0)) == 1 and permit['cpu'] in os.sched_getaffinity(0), 'One root-selected CPU')
    require(permit['wall_seconds'] == 150 and permit['device_additional_bytes'] == 2 * 2**30
            and permit['device_reserve_bytes'] == 2 * 2**30, 'Exact bounded operation cost')
    require(Path(args.output).is_absolute() and Path(args.output).resolve() == Path(args.output)
            and not Path(args.output).exists() and permit['output'] == args.output, 'Fresh exact owned result')
    pins = permit['source_sha256']
    native = HERE.parents[1] / '.venv/lib/python3.12/site-packages/vllm'
    required = {str(Path(__file__).resolve()), str(OPERATION), str(INVERSE), str(native / '_custom_ops.py'),
                str(native / 'scalar_type.py'), str(native / 'model_executor/layers/quantization/utils/marlin_utils.py')}
    ct = native.parent / 'compressed_tensors'
    required.update(str(ct / part) for part in (
        'compressors/pack_quantized/base.py', 'compressors/pack_quantized/helpers.py',
        'quantization/lifecycle/forward.py', 'quantization/lifecycle/forward_helpers.py'))
    required.add(str(HERE.parents[2] / 'grpo_workstation_lab/adapters/qat_actor_native_marlin_linear_v4.py'))
    require(required <= set(pins) and pins[str(OPERATION)] == OPERATION_SHA, 'Exact worker/operation source closure')
    require(0 < len(pins) <= 32, 'Bounded complete reviewed source closure')
    total = 0
    for name, digest in pins.items():
        source = Path(name)
        require(source.is_absolute() and source.resolve() == source and source.suffix == '.py', 'Only canonical source pins')
        total += source.stat().st_size
        require(total <= 64 * 2**20 and sha(source) == digest, 'Current exact source pins')
    require(permit['review_sha256'] and permit['library_authority_sha256'] and permit['lease_authority_sha256'],
            'Root must retain independent review/native library/lease authority links')
    validate_witness(permit['checkpoint_witness'])
    return permit


def file_identity(st):
    return [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]


def validate_witness(w):
    require(w['path'] == str(CHECKPOINT) and CHECKPOINT.resolve() == CHECKPOINT,
            'Exact current original model checkpoint path')
    require(w['root_header_verified'] is True and w['header_bytes'] <= 8*2**20
            and w['header_bytes'] > 0 and len(w['header_sha256']) == 64,
            'Root actual header witness must precede admission')
    require(w['stat'] == file_identity(CHECKPOINT.stat()), 'Closed checkpoint identity differs')
    stem = 'model.language_model.layers.0.self_attn.'
    require(w['group_stems'] in ([stem+'q_proj', stem+'k_proj', stem+'v_proj'],
                               [stem+'q_proj', stem+'k_proj', stem+'k_proj']), 'Exact native QKV group')
    expected = {}
    for source, n in zip(w['group_stems'], (8192, 4096, 4096)):
        expected[source+'.weight_packed'] = ('I32', [n, 672], n*672*4)
        expected[source+'.weight_scale'] = ('BF16', [n, 168], n*168*2)
    expected[stem+'q_proj.weight_shape'] = ('I64', [2], 16)
    require(set(w['descriptors']) == set(expected), 'Only original selected payload descriptors')
    intervals = []
    for key, (dtype, shape, size) in expected.items():
        d = w['descriptors'][key]
        require(set(d) == {'dtype', 'shape', 'data_offsets'} and d['dtype'] == dtype
                and d['shape'] == shape, 'Actual header dtype/shape differs: '+key)
        a, b = d['data_offsets']
        require(type(a) is int and type(b) is int and 0 <= a < b
                and b-a == size and 8+w['header_bytes']+b <= w['stat'][2], 'Payload offset/length differs')
        intervals.append((a,b))
    intervals.sort()
    require(all(a[1] <= b[0] for a,b in zip(intervals,intervals[1:])), 'Overlapping selected payloads')
    total = sum(b-a for a,b in intervals)
    require(total == w['payload_bytes'] and total <= 50*2**20, 'Hold: selected payload exceeds root cap')


def read_original(torch, w):
    # One open FD, one header pass, one read per unique selected payload. Never
    # hash or mmap the complete model. Bind both open-FD and closed-path identity.
    validate_witness(w)
    tensors, receipts = {}, {}
    with CHECKPOINT.open('rb') as stream:
        require(file_identity(os.fstat(stream.fileno())) == w['stat'], 'Opened checkpoint differs')
        prefix = stream.read(8)
        require(len(prefix) == 8 and struct.unpack('<Q', prefix)[0] == w['header_bytes'], 'Header length differs')
        raw = stream.read(w['header_bytes'])
        require(len(raw) == w['header_bytes'] and hashlib.sha256(raw).hexdigest() == w['header_sha256'],
                'Actual header differs from reviewed root witness')
        header = json.loads(raw)
        require(all(header.get(key) == desc for key,desc in w['descriptors'].items()), 'Actual descriptors differ')
        stem = 'model.language_model.layers.0.self_attn.'
        v = stem+'v_proj'
        require((v+'.weight_packed' in header) == (w['group_stems'][2] == v), 'Native missing-V fallback differs')
        for source in set(w['group_stems']):
            require(not any(source+'.'+suffix in header for suffix in
                    ('weight_zero_point','weight_g_idx','weight_global_scale')), 'Unsupported extra quantization state')
        for key,d in sorted(w['descriptors'].items(), key=lambda item:item[1]['data_offsets'][0]):
            a,b = d['data_offsets']; stream.seek(8+w['header_bytes']+a)
            raw = bytearray(stream.read(b-a))
            require(len(raw) == b-a, 'Short selected payload read')
            receipts[key] = {'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}
            dtype = {'I32':torch.int32,'BF16':torch.bfloat16,'I64':torch.int64}[d['dtype']]
            tensors[key] = torch.frombuffer(raw,dtype=dtype).reshape(d['shape'])
        require(file_identity(os.fstat(stream.fileno())) == w['stat'], 'Open checkpoint mutated')
    require(file_identity(CHECKPOINT.stat()) == w['stat'], 'Closed checkpoint mutated')
    require(tensors[stem+'q_proj.weight_shape'].tolist() == [8192,5376], 'Original represented Q shape differs')
    return tensors, receipts


def split_reference(torch, left, right):
    """Different FP32 reduction partition; no higher-precision dtype."""
    result = torch.zeros((left.shape[0], right.shape[1]), device=left.device, dtype=torch.float32)
    for start in range(0, left.shape[1], 256):
        result.add_(left[:, start:start+256] @ right[start:start+256])
    return result


def compare(torch, candidate, reference, alternate, product_sum):
    eps = 1e-30
    difference = (candidate.float() - reference).abs()
    uncertainty = (alternate - reference).abs()
    bound = .02 * product_sum + 1e-5
    stability_bound = .0001 * product_sum + 1e-6
    relative = (candidate.float() - reference).norm() / reference.norm().clamp_min(eps)
    stability = (alternate - reference).norm() / reference.norm().clamp_min(eps)
    finite = bool(torch.isfinite(candidate).all() and torch.isfinite(reference).all()
                  and torch.isfinite(alternate).all() and torch.isfinite(product_sum).all())
    # Reserve measured oracle uncertainty instead of treating FP32 as exact.
    passed = finite and bool(relative <= .01) and bool(stability <= .0001)
    passed = passed and bool((uncertainty <= stability_bound).all()) and bool((difference + uncertainty <= bound).all())
    return {'passed': passed, 'relative_l2': float(relative), 'reference_relative_l2_spread': float(stability),
            'absolute_error_max': float(difference.max()), 'reference_max_spread': float(uncertainty.max()),
            'error_quantiles_50_95_99': [float(x) for x in torch.quantile(difference.flatten(),
                torch.tensor([.5, .95, .99], device=difference.device))],
            'outliers': int((difference + uncertainty > bound).sum()),
            'reference_outliers': int((uncertainty > stability_bound).sum()),
            'max_bound_ratio_with_uncertainty': float(((difference + uncertainty) / bound).max()),
            'near_zero_reference_count': int((reference.abs() <= 1e-5).sum())}


def execute(permit):
    # Root parent supplies an outer timeout too; this is the inner CPU alarm.
    signal.alarm(150)
    import torch
    from vllm import _custom_ops as ops
    from vllm.model_executor.layers.quantization.utils import marlin_utils as marlin
    from vllm.scalar_type import scalar_types

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.set_float32_matmul_precision('highest')
    require(torch.cuda.device_count() == 1, 'Only one admitted device visible')
    device = torch.device('cuda', 0)
    free, total = torch.cuda.mem_get_info(device)
    require(free >= 4 * 2**30, '2GiB operation bound plus2GiB reserve before allocating')
    baseline = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    spec = importlib.util.spec_from_file_location('resident_vjp_operation', OPERATION)
    operation = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(operation)
    inverse_spec = importlib.util.spec_from_file_location('original_q_inverse', INVERSE)
    inverse_module = importlib.util.module_from_spec(inverse_spec)
    inverse_spec.loader.exec_module(inverse_module)
    from compressed_tensors.compressors.pack_quantized.base import PackedQuantizationCompressor
    from compressed_tensors.compressors.pack_quantized.helpers import unpack_from_int32
    from compressed_tensors.quantization import QuantizationConfig
    config_path = CHECKPOINT.parent / 'config.json'
    require(0 < config_path.stat().st_size <= 65536, 'Bounded config metadata')
    config_raw = config_path.read_bytes()
    require(len(config_raw) <= 65536 and hashlib.sha256(config_raw).hexdigest() == permit['config_sha256'], 'Original config changed')
    config = json.loads(config_raw)
    scheme = QuantizationConfig.model_validate(config['quantization_config']).config_groups['group_0']
    require(scheme.weights.num_bits == 4 and scheme.weights.group_size == 32 and scheme.weights.symmetric is True,
            'Original symmetric group32 W4 contract')
    tensors, payload_receipt = read_original(torch, permit['checkpoint_witness'])
    stems = permit['checkpoint_witness']['group_stems']
    q_cpu = torch.cat([tensors[stem+'.weight_packed'] for stem in stems],dim=0)
    s_cpu = torch.cat([tensors[stem+'.weight_scale'] for stem in stems],dim=0)
    q_original = tensors[stems[0]+'.weight_packed'].to(device)
    s_original = tensors[stems[0]+'.weight_scale'].to(device)
    original_shape = tensors[stems[0]+'.weight_shape']
    weight = inverse_module.represented_q_weight(torch,q_original,s_original)
    independent_integer = unpack_from_int32(q_original,4,original_shape)
    require(independent_integer.dtype == torch.int8 and tuple(independent_integer.shape) == (8192,5376),
            'Independent CT integer representation')
    for nibble in range(8):
        require(torch.equal(independent_integer[:,nibble::8], ((q_original >> (4*nibble)) & 15)-8),
                'Independent CT integer inverse differs')
    integer_range = [int(independent_integer.min()), int(independent_integer.max())]
    require(-8 <= integer_range[0] <= integer_range[1] <= 7, 'Signed W4 range')
    control = PackedQuantizationCompressor.decompress({'weight_packed':q_original,
        'weight_scale':s_original,'weight_shape':original_shape},scheme)['weight'].to(torch.bfloat16)
    require(control.dtype == weight.dtype == torch.bfloat16 and torch.equal(control,weight)
            and bool(torch.isfinite(weight).all()) and bool(torch.isfinite(s_original).all()),
            'Independent original represented BF16 weight mismatch/nonfinite')
    inverse_diagnostic = {'passed':True,'integer_range':integer_range,'integer_exact':True,
        'represented_BF16_exact':True,'shape':[8192,5376],'dense_bytes':weight.numel()*2}
    del control, independent_integer, q_original, s_original, tensors, original_shape
    generator = torch.Generator(device=device).manual_seed(20261011)
    n, k, fused_n = 8192, 5376, 16384
    require(tuple(q_cpu.shape) == (fused_n,k//8) and tuple(s_cpu.shape) == (fused_n,k//32), 'Original fused QKV shapes')
    require(marlin.marlin_padded_nk(fused_n,k,32) == (fused_n,k), 'Original native requires no padding')
    # Match _native_prepared: original INT32 [N,K/8] -> [K/8,N].
    native_q = ops.gptq_marlin_repack(q_cpu.t().contiguous().to(device),
        size_k=k,size_n=fused_n,num_bits=4,is_a_8bit=False)
    native_scales = marlin.marlin_permute_scales(s_cpu.t().contiguous().to(device),
        size_k=k,size_n=fused_n,group_size=32,is_a_8bit=False)
    empty = marlin.marlin_make_empty(device)
    workspace = marlin.marlin_make_workspace_new(device)
    del q_cpu,s_cpu
    native_returns = []
    def native_forward(x):
        require(marlin.should_use_atomic_add_reduce(x.shape[0], fused_n, k, device, x.dtype) is False,
                'Original native no-atomic-add route')
        result = marlin.apply_gptq_marlin_linear(x, native_q, native_scales, empty, workspace,
            scalar_types.uint4b8, output_size_per_partition=fused_n, input_size_per_partition=k,
            bias=None, use_fp32_reduce=True, input_dtype=torch.bfloat16)
        result = result[..., :8192].contiguous()
        native_returns.append(result)
        return result
    apply = operation.build(torch, native_forward, max_rows=64, max_dense_bytes=n*k*2)
    reports = []
    for rows in (1, 2, 6, 64):
        x = torch.randn((rows, k), device=device, dtype=torch.bfloat16, generator=generator).requires_grad_(True)
        incoming = torch.randn((rows, n), device=device, dtype=torch.bfloat16, generator=generator)
        def forbid_saved_tensor(tensor):
            raise RuntimeError('Resident base must not invoke saved-tensor hooks / CPU offload')
        with torch.autograd.graph.saved_tensors_hooks(forbid_saved_tensor, lambda tensor:tensor):
            y = apply(x, weight)
        require(len(native_returns) == 1 and torch.equal(y, native_returns.pop()), 'Unchanged actual native forward values')
        y.backward(incoming)
        require(weight.grad is None and x.grad is not None, 'Only original input receives base VJP')
        direct = operation.input_vjp(torch, incoming, weight, max_rows=64, max_dense_bytes=n*k*2)
        require(torch.equal(x.grad, direct), 'Actual autograd equals direct declared VJP')
        xf, wf, gf = x.detach().float(), weight.float(), incoming.float()
        fref, bref = xf @ wf.t(), gf @ wf
        forward = compare(torch, y, fref, split_reference(torch, xf, wf.t()), xf.abs() @ wf.abs().t())
        backward = compare(torch, x.grad, bref, split_reference(torch, gf, wf), gf.abs() @ wf.abs())
        reports.append({'rows': rows, 'forward': forward, 'input_vjp': backward})
        del x, incoming, y, direct, xf, wf, gf, fref, bref
        require(torch.cuda.max_memory_allocated(device) - baseline <= 2 * 2**30, 'Operation allocation bound')
    torch.cuda.synchronize(device)
    require(torch.cuda.mem_get_info(device)[0] >= 2 * 2**30, 'Device reserve after real operation')
    return {'schema': 'grpo31_original_weight_operation_result_v1', 'passed': all(
        row['forward']['passed'] and row['input_vjp']['passed'] for row in reports), 'cases': reports,
        'shape_NK': [n, k], 'group_size': 32, 'FP64_calls': 0, 'reference_dtype': 'FP32',
        'represented_operand_dtype': 'BF16', 'actual_native_marlin': True,
        'additional_peak_bytes': torch.cuda.max_memory_allocated(device) - baseline,
        'actual_checkpoint_inverse_qualified': True, 'inverse_diagnostic':inverse_diagnostic,
        'payload_receipt':payload_receipt, 'checkpoint_witness':permit['checkpoint_witness'],
        'fused_shape_NK':[fused_n,k], 'output_slice':[0,8192], 'controlled_XG':True,
        'TRAIN_task':{'number':6,'instance_id':'rich_3882'}, 'saved_tensor_hook_calls':0, 'full_policy_gradient_qualified': False,
        'optimizer_steps': 0, 'full_cycle_qualified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--permit')
    parser.add_argument('--permit-sha256')
    parser.add_argument('--output')
    args = parser.parse_args()
    if not args.execute:
        require(not any((args.permit, args.permit_sha256, args.output)), 'Execution arguments need explicit execute')
        print(json.dumps({'status': 'DEFAULT_OFF', 'framework_imports': 0, 'GPU_calls': 0, 'FP64_calls': 0}))
        return
    permit = admit(args)
    began = time.monotonic()
    try:
        result = execute(permit)
    except Exception as error:
        with Path(args.output).open('x') as stream:
            json.dump({'passed': False, 'error_type': type(error).__name__, 'error': str(error),
                       'elapsed_seconds': time.monotonic()-began, 'permit_sha256': args.permit_sha256}, stream)
        raise
    result.update(elapsed_seconds=time.monotonic()-began, permit_sha256=args.permit_sha256)
    with Path(args.output).open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    require(result['passed'], 'Numerical screen failed; retained exact result')


if __name__ == '__main__': main()
