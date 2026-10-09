"""Default-off grouped-M visit-order screen with exact saved all-head outputs."""
from pathlib import Path

import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_probe_v1 as prior
import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_grouped_kernel_v1 as kernels

original,HERE,ROOT,UUID = prior.original,prior.HERE,prior.ROOT,prior.UUID
CONFIG = prior.CONFIG
GROUPS = (1,4,8)
PREP = HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-grouped-preparation-v1.json'
POLICY = {**prior.POLICY,'reference_reuses':0,'new_GPU_F64_contractions':0,'CPU_F64_contractions':0,
          'group_M':list(GROUPS),'exact_BF16_output_mismatch_budget':0,'retain_native_and_batch_outputs_outside_timing':False}
_COMPILED = {}


def grouped_mm(a,b,name,group):
    import torch
    original.require(group in GROUPS and name in CONFIG and a.dtype == b.dtype == torch.bfloat16
        and a.is_cuda and b.is_cuda and tuple(a.shape) == (8,7437,7437) and tuple(b.shape) == (8,7437,512)
        and tuple(a.stride()) == (7437**2,7437,1) and tuple(b.stride()) == (0,512,1)
        and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'Exact represented native batch and precision')
    config = CONFIG[name]
    function = kernels.kahan_kernel() if name == 'forward-AV' else kernels.neumaier_kernel()
    result = torch.empty((8,7437,512),device=a.device,dtype=torch.bfloat16)
    extra = [config['mode']] if name == 'backward-QK-1' else []
    compiled = function[(kernels.triton.cdiv(7437,config['block_M'])*kernels.triton.cdiv(512,config['block_N']),8)](
        a,b,result,7437,512,7437,a.stride(0),b.stride(0),result.stride(0),*a.stride()[1:],*b.stride()[1:],
        config['block_M'],config['block_N'],config['block_K'],config['chunk_K'],*extra,group,
        num_warps=config['num_warps'],num_stages=config['num_stages'],enable_fp_fusion=config['enable_fp_fusion'])
    _COMPILED[(name,group)] = compiled
    return result


def golden_outputs(case,plan):
    import numpy as np
    import torch
    link = plan['prior_independent_CPU_audit']
    original.require(original.sha(link['path']) == link['sha256'],'Earned actual independent all16 audit')
    audit = original.read(link['path'])
    original.require(audit['status'] == 'ACTUAL8_HEAD_BATCH_STRICT_GATES_PASS'
        and audit['all16_actual_head_case_gates_pass'] is True and audit['independent_full_array_recompute'] is True
        and audit['actual_owned_import_closure_complete'] is True
        and audit['operation_result_sha256'] == plan['prior_actual_GPU_result']['sha256'],'Prior actual complete candidate qualification')
    previous_case = next(c for c in audit['cases'] if c['name'] == case['name'])
    original.require(previous_case['original_capture'] == case['proof']
        and previous_case['actual_heads'] == list(range(8)),'Identical represented inputs and every actual head')
    values,bindings = {},{}
    for arm in ('native_bmm','batched_hybrid'):
        record = plan['golden_outputs'][case['name']][arm]
        original.require(record == previous_case['retained_BF16_outputs'][arm]
            and record['original_capture'] == case['proof'] and record['actual_heads'] == list(range(8))
            and record['dtype'] == 'uint16_BF16_bits' and record['shape'] == [8,7437,512]
            and record['stride'] == [7437*512,512,1] and record['outside_timed_windows'] is True
            and original.sha(record['path']) == record['sha256'],'Exact audited original golden BF16 binding')
        mapped = np.load(record['path'],allow_pickle=False,mmap_mode='r')
        original.require(mapped.dtype == np.uint16 and mapped.shape == (8,7437,512) and mapped.flags.c_contiguous,'Golden all-head represented array')
        values[arm] = torch.from_numpy(np.array(mapped,copy=True)).to('cuda')
        bindings[arm] = record
        del mapped
    return values,bindings


def exact_bytes(value,target):
    import torch
    original.require(value.dtype == torch.bfloat16 and tuple(value.shape) == (8,7437,512)
        and tuple(value.stride()) == (7437*512,512,1) and target.dtype == torch.uint16
        and target.shape == value.shape and bool(torch.isfinite(value).all()),'Finite actual complete BF16 result')
    actual,expected = value.view(torch.int16),target.view(torch.int16)
    unequal = actual != expected
    counts = unequal.reshape(8,-1).sum(dim=1).cpu().tolist()
    coordinates = []
    for head in range(8):
        if counts[head] and len(coordinates) < 32:
            indices = torch.nonzero(unequal[head],as_tuple=False)[:32-len(coordinates)].cpu().tolist()
            for row,col in indices:
                coordinates.append(dict(head=head,row=row,column=col,
                    actual_BF16_bits=int(actual[head,row,col].item()) & 65535,
                    expected_BF16_bits=int(expected[head,row,col].item()) & 65535))
    return dict(all_actual_heads=list(range(8)),per_head_mismatches=counts,total_mismatches=sum(counts),
        exact_BF16_bytes=sum(counts) == 0,finite=True,first32_mismatch_coordinates=coordinates)


def compiled_metadata(output):
    records = {}
    items = [('old-batch-'+name,kernel,prior.kernels) for name,kernel in prior._COMPILED.items()]
    items += [('grouped-M'+str(group)+'-'+name,kernel,kernels) for (name,group),kernel in _COMPILED.items()]
    for stem,kernel,module in items:
        links = {}
        for kind,data in (('ptx',kernel.asm['ptx'].encode()),('cubin',kernel.asm['cubin'])):
            path = output/(stem+'.'+kind)
            with path.open('xb') as stream:stream.write(data)
            links[kind] = dict(path=str(path),sha256=original.sha(path),bytes=len(data))
        records[stem] = dict(n_regs=kernel.n_regs,n_spills=kernel.n_spills,shared_bytes=kernel.metadata.shared,
            compiler_hash=kernel.hash,target_arch=kernel.metadata.target.arch,num_warps=kernel.metadata.num_warps,
            source_path=str(Path(module.__file__)),source_sha256=original.sha(module.__file__),artifacts=links)
    original.require(len(records) <= 8 and sum(a['bytes'] for r in records.values() for a in r['artifacts'].values()) <= 16*2**20,
        'Bounded every actually launched fixed-geometry kernel binary pair')
    return records


def patches():
    raw = prior.source()
    first = raw.index('            reference_cpu,reference_bindings = reference_heads(case,plan)')
    last = raw.index('            results.append(',first)
    return [
        ('    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n'
         '    import e2b_gelu_product_backward_readout_resume_20261008\n    import sft31_sdpa_fp64_reference_v1\n'
         '    import sft31_attention_tail_audit_v1\n',''),
        ("    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / torch.cuda.get_device_properties(0).total_memory)\n",
         "    properties = torch.cuda.get_device_properties(0)\n"
         "    device_L2_cache_bytes = getattr(properties, 'L2_cache_size', None)\n"
         "    torch.cuda.set_per_process_memory_fraction(11 * 2**30 / properties.total_memory)\n"),
        ("            candidates = (('batched_hybrid', lambda: batch_mm(a,b,case['name'])),\n"
         "                          ('sequential_hybrid_control', lambda: sequential_mm(a,b,case['name'])))\n",
         "            candidates = (('old_batch_control', lambda: prior.batch_mm(a,b,case['name'])),\n"
         "                          ('grouped_M1', lambda: grouped_mm(a,b,case['name'],1)),\n"
         "                          ('grouped_M4', lambda: grouped_mm(a,b,case['name'],4)),\n"
         "                          ('grouped_M8', lambda: grouped_mm(a,b,case['name'],8)))\n"),
        (raw[first:last],
         "            golden,golden_bindings = golden_outputs(case,plan)\n"
         "            native,native_repeat = native_bmm(),native_bmm()\n"
         "            repeat_exact = torch.equal(native.view(torch.int16),native_repeat.view(torch.int16))\n"
         "            regression = {'native_bmm_saved_control': exact_bytes(native,golden['native_bmm'])}\n"
         "            del native,native_repeat\n"
         "            for arm,function in candidates:\n"
         "                value = function()\n"
         "                regression[arm] = exact_bytes(value,golden['batched_hybrid'])\n"
         "                del value\n"
         "                screened[arm]['exact_output_regression_evaluated'] = True\n"
         "                screened[arm]['exact_BF16_bytes'] = regression[arm]['exact_BF16_bytes']\n"
         "                screened[arm]['prior_strict_gates_inherited'] = regression[arm]['exact_BF16_bytes']\n"
         "                if screened[arm]['ratio_to_native_bmm'] <= POLICY['stop_slower_ratio']:\n"
         "                    screened[arm]['status'] = 'SCREENED_AND_BYTE_REGRESSED'\n"
         "                gate()\n"
         "            require(regression['old_batch_control']['exact_BF16_bytes'], 'Original qualified batch control changed')\n"),
        ("reference='All8 previously audited F64 head references; unchanged individual head RMS budgets; no new F64 contractions',",
         "reference='Exact original BF16 batch outputs independently qualified against all16 unchanged represented head references; zero new F64 reads or contractions',"),
        ('timing=timings, numerical=numerical, screen=screened, reused_F64_references=reference_bindings, retained_BF16_outputs=retained_outputs,',
         'timing=timings, exact_output_regression=regression, screen=screened, reused_BF16_outputs=golden_bindings,'),
        ('            del reference_cpu, stored, operands, a, b\n','            del golden, stored, operands, a, b\n'),
        ("schema='e2b_attention_bmm_alignment_batch_operation_v1'","schema='e2b_attention_bmm_alignment_grouped_batch_operation_v1'"),
        ('new_GPU_F64_contractions=0, CPU_F64_contractions=0, reference_reuses=16,',
         'new_GPU_F64_contractions=0, CPU_F64_contractions=0, F64_array_reads=0, reference_reuses=0,'),
        ('            sequential_control_includes_final_stack_allocation_and_copy=True,\n',
         '            grouped_M=list(GROUPS), device_reported_L2_cache_bytes=device_L2_cache_bytes,\n'
         '            actual_launched_kernel_metadata_exhaustive_for_fixed_arms=True,\n'
         '            inherited_prior_sequential_control_JIT_coverage_unestablished=True,\n'),
    ]


def source():
    code = prior.source()
    for before,after in patches():
        original.require(code.count(before) == 1,'Exact original grouped operation seam')
        code = code.replace(before,after,1)
    return code


def inverse(code):
    for before,after in reversed(patches()):
        if not after:
            # The removed numerical imports immediately preceded the existing source guard.
            seam = '    owned_modules = guard_owned_modules(plan)\n'
            original.require(code.count(seam) == 1,'Unique original owned-module guard seam')
            code = code.replace(seam,before+seam,1)
        else:
            original.require(code.count(after) == 1,'Exact grouped inverse seam')
            code = code.replace(after,before,1)
    return code


def run(plan,output):
    namespace = {**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'POLICY':POLICY,
        'CONFIG':CONFIG,'GROUPS':GROUPS,'prior':prior,'capture_cases':prior.capture_cases,'plan_contract':prior.plan_contract,
        'guard_owned_modules':prior.prior.capture.guard_owned_modules,'grouped_mm':grouped_mm,
        'golden_outputs':golden_outputs,'exact_bytes':exact_bytes,'compiled_metadata':compiled_metadata}
    exec(compile(source(),__file__+':original-envelope-grouped-tile-order','exec'),namespace)
    return namespace['run'](plan,output)


if __name__ == '__main__':
    parser = original.argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',action='store_true')
    parser.add_argument('--plan',type=Path)
    parser.add_argument('--output',type=Path)
    args = parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"framework_GPU_HTTP_calls":0}')
    else:
        original.require(args.plan and args.output,'Exact root plan/fresh output required')
        run(args.plan,args.output)
