"""Bounded retained-input local attention diagnostic; GPU dispatch belongs to the queue."""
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
FIXTURE = Path('/alex/gemma-swe-training-perf/native-early-capture-v4-queue/jobs/'
               'baseline32k-small-SFT-native-early-capture-v4/worker/native-early')
OPERATION = HERE.parent / 'baseline32k-small-sft-window-attention-operation-v1.py'
PINS = {
    'operands.safetensors': '234c3bb109d4507f622281386f67977d97db3c63994da675ab126ab5693fc74c',
    'mask-rows.safetensors': '9f833b0899fe27a6850ebbeeff128aa9c23c061d5a37567fef1b5d948cc652e0',
    'metadata.json': '96426b2605a9d511b23eac763fb4b91ae2f5a9e1b833619d733a40e9dd5f04fa',
}
OPERATION_SHA = '2212703875bdd8095fe85abc73853571faaf522070e80306fce957ec6fb5fd36'
POLICY = {
    'forward_relative_L2_max': .01, 'gradient_relative_L2_max': .02,
    'forward_max_error_over_reference_peak': .10,
    'gradient_max_error_over_reference_peak': .20,
    'reason': 'BF16 rounding screen against represented-input FP32 softmax/VJP; '
              'whole-tensor and peak-relative limits avoid per-coordinate relative tests near zero.',
    'percentiles': 'At most 65536 fixed evenly spaced elements; norms, maxima and row blocks use every element.',
    'scope': 'Operation screen only; prior full-training failure remains failed.',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda: file.read(2**20), b''):
            digest.update(block)
    return digest.hexdigest()


def inspect_fixture():
    for name, digest in PINS.items():
        if sha(FIXTURE / name) != digest:
            raise ValueError('Retained fixture changed: ' + name)
    if sha(OPERATION) != OPERATION_SHA:
        raise ValueError('Retained window operation changed')
    with (FIXTURE / 'operands.safetensors').open('rb') as file:
        size = struct.unpack('<Q', file.read(8))[0]
        header = json.loads(file.read(size))
    metadata = json.loads((FIXTURE / 'metadata.json').read_text())
    call = metadata['layer1']
    if (call['scale'] != 1 or call['dropout'] != 0 or call['module_window'] != 512
            or call['effective_HF_SDPA_is_causal'] is not False
            or call['q_length'] != 32212 or call['kv_length'] != 32212
            or call['actual_mask']['dtype'] != 'torch.bool'):
        raise ValueError('Retained native call differs')
    return metadata, header


def local_mask(torch, queries, keys, window):
    return (keys <= queries) & (keys > queries - window)


def tiled_reference(torch, query, key, value, incoming, *, window=512, tile=128,
                    dtype=None):
    """Ideal local softmax and full shared-KV VJP, accumulating overlap in FP32."""
    dtype = dtype or torch.float32
    q, k, v = (x.to(dtype) for x in (query, key, value))
    g = incoming.transpose(1, 2).to(dtype)
    length = q.shape[2]
    y, dq = torch.empty_like(q), torch.empty_like(q)
    dk, dv = torch.zeros_like(k), torch.zeros_like(v)
    with torch.no_grad():
        for begin in range(0, length, tile):
            end = min(begin + tile, length)
            lower = max(0, begin - window + 1)
            qi, ki = torch.arange(begin, end, device=q.device), torch.arange(lower, end, device=q.device)
            allowed = local_mask(torch, qi[:, None], ki[None, :], window)
            qs, ks, vs, gs = q[:, :, begin:end], k[:, :, lower:end], v[:, :, lower:end], g[:, :, begin:end]
            probability = (qs @ ks.transpose(-1, -2)).masked_fill(~allowed, -float('inf')).softmax(-1)
            y[:, :, begin:end] = probability @ vs
            dp = gs @ vs.transpose(-1, -2)
            ds = probability * (dp - (probability * dp).sum(-1, keepdim=True))
            dq[:, :, begin:end] = ds @ ks
            dk[:, :, lower:end] += (ds.transpose(-1, -2) @ qs).sum(1, keepdim=True)
            dv[:, :, lower:end] += (probability.transpose(-1, -2) @ gs).sum(1, keepdim=True)
    return {'Y': y.transpose(1, 2), 'dQ': dq, 'dK': dk, 'dV': dv}


def metrics(torch, actual, reference, name):
    # Normalize all layouts to B,H,T,D, and work in small blocks to bound memory.
    a = actual.transpose(1, 2) if name == 'Y' else actual
    b = reference.transpose(1, 2) if name == 'Y' else reference
    squares, errors, peak, maximum = [], [], [], []
    blocks, worst, first_difference = [], [], None
    row_error, row_norm = [], []
    for begin in range(0, a.shape[2], 128):
        end = min(begin + 128, a.shape[2])
        aa, bb = a[:, :, begin:end].float(), b[:, :, begin:end].float()
        delta = aa - bb
        if not bool(torch.isfinite(aa).all() & torch.isfinite(bb).all()):
            return {'finite': False, 'passed': False}
        nr, er = bb.double().square().sum().item(), delta.double().square().sum().item()
        mx, pk = delta.abs().max().item(), bb.abs().max().item()
        squares.append(nr); errors.append(er); peak.append(pk); maximum.append(mx)
        blocks.append({'begin': begin, 'end': end, 'relative_L2': (er / nr)**.5 if nr else None,
                       'reference_norm': nr**.5, 'maximum_absolute_error': mx})
        rr = delta.double().square().mean((0, 1, 3)).sqrt()
        row_error.extend(rr.tolist())
        row_norm.extend(bb.double().square().mean((0, 1, 3)).sqrt().tolist())
        changed = delta.ne(0).any((0, 1, 3)).nonzero()
        if first_difference is None and len(changed):
            first_difference = begin + int(changed[0])
        values, indices = delta.abs().flatten().topk(min(16, delta.numel()))
        for value_, index in zip(values.tolist(), indices.tolist()):
            d = a.shape[-1]; head, rem = divmod(index, (end-begin)*d)
            row, coordinate = divmod(rem, d)
            worst.append({'head': head, 'row': begin + row, 'coordinate': coordinate,
                          'absolute_error': value_, 'actual': float(aa[0, head, row, coordinate]),
                          'reference': float(bb[0, head, row, coordinate])})
    norm, error = sum(squares)**.5, sum(errors)**.5
    rms = norm / b.numel()**.5
    limit = POLICY['forward_relative_L2_max' if name == 'Y' else 'gradient_relative_L2_max']
    peak_limit = POLICY['forward_max_error_over_reference_peak' if name == 'Y' else 'gradient_max_error_over_reference_peak']
    relative = error / norm if norm else (0. if error == 0 else None)
    peak_relative = max(maximum) / max(peak) if max(peak) else (0. if not max(maximum) else None)
    # Sampling by original flattened layout avoids a full contiguous copy.
    flat_indices = torch.linspace(0, actual.numel()-1, min(65536, actual.numel()), device=actual.device).long()
    coords = torch.unravel_index(flat_indices, actual.shape)
    sample_error = (actual[coords].float() - reference[coords].float()).abs()
    quantiles = torch.tensor([0., .5, .9, .99, .999, 1.], device=actual.device)
    boundary = {str(row): {'error_RMS': row_error[row], 'reference_RMS': row_norm[row]}
                for row in (0, 1, 127, 128, 255, 256, 510, 511, 512, 513, 1023, 1024, a.shape[2]-1)
                if row < a.shape[2]}
    return {'finite': True, 'passed': relative is not None and relative <= limit and peak_relative is not None and peak_relative <= peak_limit,
            'relative_L2': relative, 'maximum_absolute_error': max(maximum), 'reference_RMS': rms,
            'max_error_over_reference_RMS': max(maximum)/rms if rms else None,
            'max_error_over_reference_peak': peak_relative, 'first_differing_row': first_difference,
            'sampled_absolute_error_percentiles': dict(zip(('min','p50','p90','p99','p99.9','max'), torch.quantile(sample_error, quantiles).tolist())),
            'per128_rows': blocks, 'boundary_rows': boundary,
            'largest16_errors': sorted(worst, key=lambda r:r['absolute_error'], reverse=True)[:16]}


def run(output, hybrid=None):
    signal.alarm(120)
    began = time.monotonic()
    metadata, header = inspect_fixture()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    if len(visible) != 1 or not visible[0].startswith('GPU-'):
        raise ValueError('Queue must select exactly one GPU UUID')
    import torch
    from safetensors.torch import load_file
    from torch.nn.attention import sdpa_kernel, SDPBackend
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.cuda.set_per_process_memory_fraction(12*2**30 / torch.cuda.get_device_properties(0).total_memory)
    cpu = load_file(str(FIXTURE/'operands.safetensors'))
    tensors = {}
    for name, value in cpu.items():
        info = metadata['layer1']['incoming'] if name == 'upstream_gradient' else metadata['layer1']['inputs'][name]
        tensors[name] = torch.empty_strided(info['shape'], info['stride'], dtype=value.dtype, device='cuda').copy_(value)
    del cpu
    q, k, v, g = (tensors[name] for name in ('query','key','value','upstream_gradient'))
    n = q.shape[2]
    archived_masks = load_file(str(FIXTURE/'mask-rows.safetensors'))
    keys = torch.arange(n, device='cuda')[None, :]
    mask = torch.empty((1,1,n,n), dtype=torch.bool, device='cuda')
    for begin in range(0,n,128):
        end=min(begin+128,n)
        mask[0,0,begin:end] = local_mask(torch,torch.arange(begin,end,device='cuda')[:,None],keys,512)
    checked=[]
    for name, row in archived_masks.items():
        index=int(name.removeprefix('query_'))
        if not torch.equal(mask[:,:,index:index+1].cpu(),row):
            raise ValueError('Captured native mask row differs: '+name)
        checked.append(index)
    spec=importlib.util.spec_from_file_location('retained_window',OPERATION)
    operation=importlib.util.module_from_spec(spec);spec.loader.exec_module(operation)
    window=operation.create(torch,enabled=True)
    def native(q,k,v):
        with sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION]):
            return torch.nn.functional.scaled_dot_product_attention(q,k.expand(-1,8,-1,-1),v.expand(-1,8,-1,-1),
                attn_mask=mask,dropout_p=0.,is_causal=False,scale=1.).transpose(1,2).contiguous()
    def execute(fn):
        operands=tuple(x.detach().requires_grad_(True) for x in (q,k,v))
        y=fn(*operands)
        grads=torch.autograd.grad(y,operands,g)
        return dict(zip(('Y','dQ','dK','dV'),(y.detach(),*(x.detach() for x in grads))))
    functions={'window':window}
    hybrid_sha=None
    if hybrid is not None:
        hybrid_sha=sha(hybrid)
        spec=importlib.util.spec_from_file_location('hybrid_attention',hybrid)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        functions['native_forward_window_backward']=module.create(torch,mask=mask,enabled=True)
    reference={name:t.cpu() for name,t in tiled_reference(torch,q,k,v,g).items()}
    control={name:t.cpu() for name,t in execute(native).items()}
    comparisons={}
    comparisons['native_vs_FP32']={name:metrics(torch,control[name],reference[name],name) for name in reference}
    captured=metrics(torch,control['Y'],tensors['output'].cpu(),'Y')
    native_pass=all(m['passed'] for m in comparisons['native_vs_FP32'].values()) and captured['passed']
    family_pass={'native':native_pass}
    for family,fn in functions.items():
        candidate={name:t.cpu() for name,t in execute(fn).items()}
        for suffix,target in (('FP32',reference),('native',control)):
            comparisons[family+'_vs_'+suffix]={name:metrics(torch,candidate[name],target[name],name) for name in reference}
        family_pass[family]=native_pass and all(m['passed'] for suffix in ('FP32','native')
            for m in comparisons[family+'_vs_'+suffix].values())
        del candidate
    timing={}
    for name,fn in {'native':native,**functions}.items():
        if family_pass[name]:
            times=[]
            for _ in range(2):
                torch.cuda.synchronize();start=time.monotonic()
                result=execute(fn)
                torch.cuda.synchronize();times.append(time.monotonic()-start);del result
            timing[name]=times
    result={'schema':'sft_mfu_20261013_early_attention_probe_v1','policy':POLICY,
        'status':'candidate_screen_passed' if any(family_pass[name] for name in functions) else 'accuracy_held',
        'per_family_pass':family_pass,'comparisons':comparisons,
        'native_vs_captured_output':captured,'timings_seconds':timing,'fixture':str(FIXTURE),'fixture_pins':PINS,
        'window_operation_sha256':OPERATION_SHA,'hybrid_source':str(hybrid) if hybrid else None,
        'hybrid_source_sha256':hybrid_sha,'source_sha256':sha(__file__),'GPU_UUID':visible[0],
        'mask_rows_verified':sorted(checked),'full_mask_basis':'Pinned no-cache unpadded HF causal512 construction; 20 archived rows checked exactly.',
        'reference':'FP32 tiled QK, softmax, AV and analytical VJP; same represented BF16 inputs/incoming; TF32 disabled.',
        'peak_reserved_bytes':torch.cuda.max_memory_reserved(),'seconds':time.monotonic()-began,
        'training_quality_qualified':False,'prior_full_training_failure_repaired':False,'sustained_MFU':None}
    payload=json.dumps(result,indent=2)+'\n'
    if len(payload.encode())>=5*2**20 or result['peak_reserved_bytes']>12*2**30:
        raise ValueError('Declared output/device memory cap exceeded')
    output.mkdir(parents=True,exist_ok=True)
    with (output/'result.json').open('x') as file:file.write(payload)
    print(json.dumps({'status':result['status'],'seconds':result['seconds'],'result':str(output/'result.json')}),flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true');parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--output',type=Path)
    parser.add_argument('--hybrid',type=Path,help='Optional create(torch, mask=mask, enabled=True) operation')
    args=parser.parse_args()
    if args.run:
        if args.output is None:parser.error('--run requires --output')
        run(args.output,args.hybrid)
    elif args.inspect:
        _,header=inspect_fixture();print(json.dumps({'pins':PINS,'header':header,'policy':POLICY}))
    else:print(json.dumps({'GPU_calls':0,'run_requires_queue':True,'policy':POLICY}))
