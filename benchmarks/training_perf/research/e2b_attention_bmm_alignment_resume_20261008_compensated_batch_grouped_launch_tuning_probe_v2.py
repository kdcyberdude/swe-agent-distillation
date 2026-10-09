"""Default-off dQ warp/stage screen; frozen inner arithmetic and saved actual bytes."""
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_probe_v1 as base

original,HERE,ROOT,UUID = base.original,base.HERE,base.ROOT,base.UUID
PREFIX = 'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-launch-tuning-writefix-'
PREP = HERE/(PREFIX+'preparation-v1.json')
VARIANTS = tuple((w,s) for w in (4,8) for s in (1,2,3))
CONFIG = base.CONFIG
POLICY = {**base.POLICY,'launch_variants':[list(v) for v in VARIANTS],
    'byte_change_automatically_disqualifies':False,'new_F64_contractions':0,
    'provisional_output_cap_bytes':512*2**20,'retain_only_faster_byte_changing_outputs':True}
_COMPILED = {}


def capture_cases(plan):
    link = plan['capture_audit']
    original.require(original.sha(link['path']) == link['sha256'],'Earned actual all8 capture audit')
    audit = original.read(link['path'])
    original.require(audit['capture_verified'] is True and audit['actual_fixture_rank'] == 1
        and audit['represented_heads'] == list(range(8)) and audit['input_tokens'] == 7437
        and audit['actual_owned_import_closure_complete'] is True and audit['incoming_QK_is_native_dQ_A'] is True,
        'Actual captured native incoming dQ gradient and all8 operands')
    cases = {row['name']:row for row in audit['operations']}
    original.require(set(cases) == {'forward-AV','backward-QK-1'} and len(audit['operations']) == 2,'Original capture exact two cases')
    case = cases['backward-QK-1']
    original.require(original.sha(case['proof']['path']) == case['proof']['sha256'] == plan['source_sha256'][case['proof']['path']]
        and case['original_operator'] == 'aten.bmm.default' and case['source_attention_layer'] == 4
        and case['original_result_returned'] is True,'Selected actual original dQ contraction')
    for key,shape,stride in (('A',[8,7437,7437],[7437**2,7437,1]),('B',[8,7437,512],[0,512,1]),('Y',[8,7437,512],[7437*512,512,1])):
        meta = case['tensors'][key]
        original.require(meta['shape'] == shape and meta['stride'] == stride and meta['dtype'] == 'torch.bfloat16'
            and meta['finite_checked'] is True and meta['represented_heads'] == list(range(8))
            and meta['representation'] == ('native_zero_head_stride' if key == 'B' else 'all_actual_heads')
            and meta['represented_shape'] == (shape[1:] if key == 'B' else shape),'Exact same native represented all8 strides')
    prior = plan['prior_grouped_CPU_audit']
    original.require(original.sha(prior['path']) == prior['sha256'],'Earned actual grouped CPU source/byte audit')
    qualified = original.read(prior['path'])
    row = next(r for r in qualified['cases'] if r['name'] == case['name'])
    original.require(qualified['status'] == 'ACTUAL_GROUPED8_SOURCE_AND_BYTE_AUDIT_PASS'
        and row['exact_output_regression']['grouped_M1']['exact_BF16_bytes'] is True,'Exact qualified M1 control')
    return [case]


def tuned_mm(a,b,warps,stages):
    import torch
    original.require((warps,stages) in VARIANTS and a.dtype == b.dtype == torch.bfloat16 and a.is_cuda and b.is_cuda
        and tuple(a.shape) == (8,7437,7437) and tuple(b.shape) == (8,7437,512)
        and tuple(a.stride()) == (7437**2,7437,1) and tuple(b.stride()) == (0,512,1)
        and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'Frozen actual dQ batch/precision')
    if (warps,stages) == (4,2):
        result = base.grouped_mm(a,b,'backward-QK-1',1)
        _COMPILED[(4,2)] = base._COMPILED[('backward-QK-1',1)]
        return result
    function = base.kernels.neumaier_kernel()
    result = torch.empty((8,7437,512),device=a.device,dtype=torch.bfloat16)
    compiled = function[((7437+63)//64*8,8)](a,b,result,7437,512,7437,a.stride(0),b.stride(0),result.stride(0),
        *a.stride()[1:],*b.stride()[1:],64,64,16,32,1,1,num_warps=warps,num_stages=stages,enable_fp_fusion=False)
    _COMPILED[(warps,stages)] = compiled
    return result


def retain_provisional(value,case,arm,output):
    import numpy as np
    import torch
    path = output/(arm+'-actual8-provisional-BF16-bits.npy')
    bits = value.cpu().view(torch.uint16).numpy()
    with path.open('xb') as stream:np.save(stream,bits,allow_pickle=False)
    original.require(sum(p.stat().st_size for p in output.glob('*-provisional-BF16-bits.npy')) <= 512*2**20,'Bounded faster changed-byte output retention')
    return dict(path=str(path),sha256=original.sha(path),bytes=path.stat().st_size,dtype='uint16_BF16_bits',
        shape=[8,7437,512],stride=[7437*512,512,1],actual_heads=list(range(8)),original_capture=case['proof'],
        outside_timed_windows=True,strict_saved_reference_accuracy_pending=True)


def compiled_metadata(output):
    records = {}
    for (warps,stages),kernel in _COMPILED.items():
        stem,links = 'warps'+str(warps)+'-stages'+str(stages),{}
        for kind,data in (('ptx',kernel.asm['ptx'].encode()),('cubin',kernel.asm['cubin'])):
            path = output/(stem+'.'+kind)
            with path.open('xb') as stream:stream.write(data)
            links[kind] = dict(path=str(path),sha256=original.sha(path),bytes=len(data))
        records[stem] = dict(n_regs=kernel.n_regs,n_spills=kernel.n_spills,shared_bytes=kernel.metadata.shared,
            compiler_hash=kernel.hash,target_arch=kernel.metadata.target.arch,num_warps=kernel.metadata.num_warps,
            requested_num_stages=stages,source_path=str(Path(base.kernels.__file__)),source_sha256=original.sha(base.kernels.__file__),artifacts=links)
    original.require(len(records) <= 6 and sum(a['bytes'] for r in records.values() for a in r['artifacts'].values()) <= 16*2**20,'Bounded actual launched six variant binaries')
    return records


def patches():
    raw = base.source()
    first,last = raw.index('            baseline_timing = timing(native_bmm)'),raw.index('            torch.cuda.empty_cache()')
    return [
        (raw[first:last],
         "            native_timing = timing(native_bmm)\n"
         "            control_timing = timing(lambda:tuned_mm(a,b,4,2))\n"
         "            timings = {'native_bmm':native_timing,'qualified_M1_control':control_timing}\n"
         "            screened = {}\n"
         "            best = min(native_timing['median_ms'],control_timing['median_ms'])\n"
         "            for warps,stages in VARIANTS:\n"
         "                arm = 'warps'+str(warps)+'_stages'+str(stages)\n"
         "                measured = control_timing if (warps,stages) == (4,2) else timing(lambda:tuned_mm(a,b,warps,stages))\n"
         "                timings[arm] = measured\n"
         "                screened[arm] = dict(status='STOPPED_CLEARLY_SLOWER' if measured['median_ms'] > 1.10*best else 'TIMING_SCREEN_COMPLETE',\n"
         "                    ratio_to_native_bmm=measured['median_ms']/native_timing['median_ms'],\n"
         "                    ratio_to_qualified_M1=measured['median_ms']/control_timing['median_ms'],\n"
         "                    best_seen_before_ms=best,ratio_to_best_seen_before=measured['median_ms']/best,\n"
         "                    measured_alias='qualified_M1_control' if (warps,stages) == (4,2) else None,\n"
         "                    strict_accuracy_newly_evaluated=False,byte_change_automatically_disqualifies=False)\n"
         "                best = min(best,measured['median_ms'])\n"
         "                write(output/('partial-timing-screen-'+arm+'.json'),dict(timing=timings,screen=screened))\n"
         "                gate()\n"
         "            golden,bindings = golden_outputs(case,plan)\n"
         "            native = native_bmm()\n"
         "            repeat = native_bmm()\n"
         "            repeat_exact = torch.equal(native.view(torch.int16),repeat.view(torch.int16))\n"
         "            regression = {'native_bmm_saved_control':exact_bytes(native,golden['native_bmm'])}\n"
         "            del native,repeat\n"
         "            control = tuned_mm(a,b,4,2)\n"
         "            regression['qualified_M1_control'] = exact_bytes(control,golden['batched_hybrid'])\n"
         "            require(regression['qualified_M1_control']['exact_BF16_bytes'],'Qualified unchanged M1 control bytes changed')\n"
         "            del control\n"
         "            retained = {}\n"
         "            for warps,stages in VARIANTS:\n"
         "                arm = 'warps'+str(warps)+'_stages'+str(stages)\n"
         "                value = tuned_mm(a,b,warps,stages)\n"
         "                regression[arm] = exact_bytes(value,golden['batched_hybrid'])\n"
         "                screen = screened[arm]\n"
         "                screen['exact_output_regression_evaluated'] = True\n"
         "                screen['exact_BF16_bytes'] = regression[arm]['exact_BF16_bytes']\n"
         "                screen['prior_strict_gates_inherited'] = regression[arm]['exact_BF16_bytes']\n"
         "                screen['faster_than_both_controls'] = timings[arm]['median_ms'] < min(native_timing['median_ms'],control_timing['median_ms'])\n"
         "                screen['provisional_strict_saved_reference_accuracy_required'] = not regression[arm]['exact_BF16_bytes']\n"
         "                if screen['faster_than_both_controls'] and not regression[arm]['exact_BF16_bytes']:\n"
         "                    retained[arm] = retain_provisional(value,case,arm,output)\n"
         "                if screen['status'] != 'STOPPED_CLEARLY_SLOWER':\n"
         "                    screen['status'] = 'SCREENED_AND_BYTE_REGRESSED' if regression[arm]['exact_BF16_bytes'] else 'PROVISIONAL_BYTES_CHANGED_ACCURACY_PENDING'\n"
         "                del value\n"
         "                gate()\n"
         "            results.append(dict(name=case['name'],original_capture=case['proof'],actual_heads=list(range(8)),\n"
         "                original_A_metadata=case['tensors']['A'],original_B_metadata=case['tensors']['B'],\n"
         "                timing=timings,screen=screened,exact_output_regression=regression,reused_BF16_outputs=bindings,\n"
         "                retained_faster_provisional_BF16_outputs=retained,warps4_stages2_is_qualified_control_timing_alias=True,\n"
         "                native_bmm_repeat_BF16_bytes_exact_diagnostic=repeat_exact,new_numerical_or_F64_recomputation=False))\n"
         "            del golden,stored,operands,a,b\n"),
        ("schema='e2b_attention_bmm_alignment_grouped_batch_operation_v1'","schema='e2b_attention_grouped_dQ_launch_tuning_v1'"),
        ('            grouped_M=list(GROUPS), device_reported_L2_cache_bytes=device_L2_cache_bytes,\n',
         '            grouped_M=[1], launch_variants=[list(v) for v in VARIANTS], device_reported_L2_cache_bytes=device_L2_cache_bytes,\n'),
    ]


def source():
    code = base.source()
    for before,after in patches():
        original.require(code.count(before) == 1,'Exact launch-only operation seam')
        code = code.replace(before,after,1)
    return code


def inverse(code):
    for before,after in reversed(patches()):
        original.require(code.count(after) == 1,'Exact launch-only inverse seam')
        code = code.replace(after,before,1)
    return code


def run(plan,output):
    namespace = {**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'POLICY':POLICY,
        'CONFIG':CONFIG,'VARIANTS':VARIANTS,'capture_cases':capture_cases,'plan_contract':base.prior.plan_contract,
        'guard_owned_modules':base.prior.prior.capture.guard_owned_modules,'tuned_mm':tuned_mm,
        'golden_outputs':base.golden_outputs,'exact_bytes':base.exact_bytes,'retain_provisional':retain_provisional,'compiled_metadata':compiled_metadata}
    exec(compile(source(),__file__+':original-envelope-launch-tuning','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact admitted launch plan/fresh output required')
        run(args.plan,args.output)
