"""Focused CPU cast/source diagnostic; no SDPA, model, reference or GPU execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path)
    p.add_argument('--run', action='store_true')
    args = p.parse_args()
    if not args.run:
        print('{"default_off":true,"Torch_imported":false,"GPU_calls":0}')
        return
    assert args.output and not args.output.exists() and len(os.sched_getaffinity(0)) == 2
    began = time.monotonic()
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(RuntimeError('CPU120s')))
    signal.alarm(120)
    import numpy as np
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    from sft31_sdpa_fp64_reference_v1 import rounding
    from sft31_pivot_gq_gang_readout_resume_20261008 import header, read, sha
    from sft31_suffix_kv_readout_v2_resume_20261008 import sum_and_cast
    checks = []
    def check(value, name):
        assert value, name
        checks.append(name)
    # BF16 midpoints with offsets below a FP32 half-ULP distinguish two stages
    # from direct FP64 RNE. Include ties, signed zero, BF16 subnormal edge and
    # values precisely formed by addition of two represented FP32 operands.
    near = []
    for exponent in (-120, -40, -4, 0, 17, 80):
        lo = np.ldexp(1.0, exponent)
        half_bf = np.ldexp(1.0, exponent - 8)
        offset = np.ldexp(1.0, exponent - 26)
        for sign in (-1, 1):
            near.extend(sign * (lo + half_bf + d) for d in (-offset, 0, offset))
    near.extend([0.0, -0.0, np.ldexp(1.0, -134), np.ldexp(3.0, -134)])
    values = np.array(near, dtype=np.float64)
    actual = torch.from_numpy(values).to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)
    direct = rounding(values)[1]
    via_f32 = rounding(values.astype(np.float32).astype(np.float64))[1]
    check(np.array_equal(actual, via_f32), 'tiny_actual_CPU_F64_cast_matches_F32_then_BF16')
    check(bool((direct != actual).any()), 'tiny_direct_F64_RNE_distinguished')
    tiny_disagreements = int((direct != actual).sum())
    a = np.array([1.0, -1.0, 2**-4], dtype=np.float32)
    b = np.array([2**-8 + 2**-26, -2**-8 - 2**-26, 2**-12 + 2**-30], dtype=np.float32)
    for dtype in (np.float32, np.float64):
        summed, bits = sum_and_cast(a, b, dtype)
        t = torch.zeros(a.shape, dtype=torch.float64 if dtype == np.float64 else torch.float32)
        t.add_(torch.from_numpy(a).to(t.dtype)); t.add_(torch.from_numpy(b).to(t.dtype))
        check(np.array_equal(summed.view(np.uint64 if dtype == np.float64 else np.uint32),
                             t.numpy().view(np.uint64 if dtype == np.float64 else np.uint32)),
              'tiny_original_zero_plus_first_plus_second_' + str(dtype))
        check(np.array_equal(bits, t.to(torch.bfloat16).view(torch.int16).numpy().view(np.uint16)),
              'tiny_original_CPU_cast_' + str(dtype))
    here = Path(__file__).resolve().parent
    old_plan = here / 'sft31-suffix-kv-resume-20261008-readout-admitted-plan-v2.json'
    check(sha(old_plan) == '0624b769ca2438cd7fbbd9908fe620e7d1b42b1638459b9a494000dddf50d495',
          'original_CPU_admitted_plan_pin')
    plan = read(old_plan); job = Path(plan['actual_GPU_job']['path'])
    check(sha(job/'job.json') == plan['actual_GPU_job']['manifest_sha256'], 'original_GPU_manifest_pin')
    runtime = read(job/'worker/suffix-kv.json')
    check(runtime['stages'][0]['proof_sha256'] == runtime['stages'][1]['proof_sha256'],
          'both_retained_repeat_file_hashes_identical')
    proof = Path(runtime['stages'][0]['proof'])
    entries, base = header(proof)
    def array(name, dtype):
        e = entries[name]
        return np.memmap(proof, mode='r', dtype=dtype, offset=base+e['data_offsets'][0], shape=e['shape'])
    results = {}
    for output in ('gK', 'gV'):
        parts = [array(f'gang{i}_native_{output}_partial_F32', '<f4')[...,1024:,:] for i in range(2)]
        name = 'native_F64_shared_sum_only_' + output
        pre = array(name+'_precast', '<f8'); observed = array(name, '<u2')
        computed, expected = sum_and_cast(*parts, np.float64)
        check(np.array_equal(computed.view('<u8'), pre.view('<u8')), output+'_actual_F64_precast_sum_bits_exact')
        check(np.array_equal(expected, observed), output+'_actual_CPU_F32_then_BF16_cast_bits_exact')
        direct = rounding(pre)[1]; mismatch = direct != observed
        coords = []
        for _, _, key, feature in np.argwhere(mismatch)[:16]:
            k, f = int(key), int(feature)
            coords.append({'KV_head':1,'key':1024+k,'feature':f,'FP64_precast':float(pre[0,0,k,f]),
                'FP32_intermediate':float(np.float32(pre[0,0,k,f])),
                'direct_F64_RNE_bits':int(direct[0,0,k,f]),'actual_CPU_bits':int(observed[0,0,k,f])})
        results[output] = {'elements':int(pre.size),'precast_sum_bits_exact':True,
            'actual_CPU_cast_bits_exact':True,'direct_F64_RNE_disagreements':int(mismatch.sum()),
            'largest_scope_first16_cast_disagreements':coords}
    check(not torch.cuda.is_initialized(), 'CUDA_uninitialized')
    report = {'schema':'sft31_suffix_KV_focused_CPU_cast_proof_v1','status':'PASS','checks':len(checks),
        'passed_checks':checks,'reader_source_sha256':sha(here/'sft31_suffix_kv_readout_v2_resume_20261008.py'),
        'original_reader_sha256':sha(here/'sft31_suffix_kv_readout_resume_20261008.py'),
        'original_CPU_plan':{'path':str(old_plan),'sha256':sha(old_plan)},
        'original_GPU_job':plan['actual_GPU_job'],'retained_proof':{'path':str(proof),'sha256':runtime['stages'][0]['proof_sha256']},
        'torch_version':torch.__version__,'torch_git_version':torch.version.git_version,
        'tiny_direct_RNE_disagreements':tiny_disagreements,'actual_saved_cast_observations':results,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':time.monotonic()-began,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'GPU_calls':0,
        'scope':'Only original-order same-F32-partial summation and actual CPU .to(BF16) representation; no FP64-reference accuracy assessment or operation rerun.'}
    assert report['wall_seconds'] <= 120 and report['peak_RSS_bytes'] <= 2*2**30
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'actual_cast_disagreements':{o:v['direct_F64_RNE_disagreements'] for o,v in results.items()}}))


if __name__ == '__main__':
    main()
