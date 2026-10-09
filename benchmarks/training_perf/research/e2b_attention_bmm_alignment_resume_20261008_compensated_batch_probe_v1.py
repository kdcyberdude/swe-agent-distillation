"""Default-off actual eight-head BMM versus one hybrid head-grid launch."""
import ast
import hashlib
from pathlib import Path
import re

import e2b_attention_bmm_alignment_resume_20261008_compensated_broad as prior
import e2b_attention_bmm_alignment_resume_20261008_compensated_batch_kernel_v1 as kernels

original,HERE,ROOT,UUID = prior.original,prior.HERE,prior.ROOT,prior.UUID
PREP = HERE/'e2b-attention-bmm-alignment-resume-20261008-compensated-batch-preparation-v1.json'
CONFIG = prior.CONFIG
POLICY = {**original.POLICY,'padding':[],'hybrid':CONFIG,'actual_heads':list(range(8)),
          'new_GPU_F64_contractions':0,'CPU_F64_contractions':0,'reference_reuses':16,
          'BF16_output_archive_cap_bytes':256*2**20,'retain_native_and_batch_outputs_outside_timing':True}
_COMPILED = {}


def plan_contract(prep,plan):
    original.require(prep['default_off'] is True and prep['dispatch_allowed'] is False
        and plan['default_off'] is False and plan['dispatch_allowed'] is True and plan['hold_reason'] is None
        and set(plan)-set(prep) == {'root_source_admission'},'Explicit root source/resource admission')
    for key,value in prep.items():
        if key not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):
            original.require(plan[key] == value,'Protected batch contract: '+key)
    original.require(all(plan['source_sha256'].get(p) == h for p,h in prep['source_sha256'].items()),'Prepared source/reference omitted')
    link = plan['root_source_admission']
    original.require(set(link) == {'path','sha256'} and plan['source_sha256'].get(link['path']) == link['sha256'],'Pinned root source review')


def capture_cases(plan):
    link = plan['capture_audit']
    original.require(original.sha(link['path']) == link['sha256'],'Exact successful actual capture audit')
    audit = original.read(link['path'])
    original.require(audit['capture_verified'] is True and audit['actual_fixture_rank'] == 1
        and audit['represented_heads'] == list(range(8)) and audit['input_tokens'] == 7437
        and audit['actual_owned_import_closure_complete'] is True and audit['incoming_QK_is_native_dQ_A'] is True,
        'Actual all8 rank1 global native operands/incoming provenance')
    cases = {row['name']:row for row in audit['operations']}
    original.require(set(cases) == set(prior.NAMES) and len(audit['operations']) == 2,'Both actual native batch contractions')
    for case in cases.values():
        original.require(original.sha(case['proof']['path']) == case['proof']['sha256']
            == plan['source_sha256'].get(case['proof']['path']) and case['original_operator'] == 'aten.bmm.default'
            and case['source_attention_layer'] == 4 and case['original_result_returned'] is True,'Actual original layer4 BMM proof')
        for key,shape,stride in (('A',[8,7437,7437],[7437**2,7437,1]),('B',[8,7437,512],[0,512,1]),('Y',[8,7437,512],[7437*512,512,1])):
            meta = case['tensors'][key]
            representation = 'native_zero_head_stride' if key == 'B' else 'all_actual_heads'
            original.require(meta['shape'] == shape and meta['stride'] == stride and meta['dtype'] == 'torch.bfloat16'
                and meta['finite_checked'] is True and meta['represented_heads'] == list(range(8))
                and meta['representation'] == representation and meta['represented_shape'] == (shape[1:] if key == 'B' else shape),
                'Exact native all8 heads and broadcast-stride representation')
    return [cases[name] for name in prior.NAMES]


def batch_mm(a,b,name):
    import torch
    original.require(name in prior.NAMES and a.dtype == b.dtype == torch.bfloat16 and a.is_cuda and b.is_cuda
        and tuple(a.shape) == (8,7437,7437) and tuple(b.shape) == (8,7437,512)
        and tuple(a.stride()) == (7437**2,7437,1) and tuple(b.stride()) == (0,512,1)
        and not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        and not torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,'Exact actual batch/precision contract')
    config = CONFIG[name]
    function = kernels.kahan_kernel() if name == 'forward-AV' else kernels.neumaier_kernel()
    result = torch.empty((8,7437,512),device=a.device,dtype=torch.bfloat16)
    extra = [config['mode']] if name == 'backward-QK-1' else []
    compiled = function[(kernels.triton.cdiv(7437,config['block_M']),kernels.triton.cdiv(512,config['block_N']),8)](
        a,b,result,7437,512,7437,a.stride(0),b.stride(0),result.stride(0),*a.stride()[1:],*b.stride()[1:],
        config['block_M'],config['block_N'],config['block_K'],config['chunk_K'],*extra,
        num_warps=config['num_warps'],num_stages=config['num_stages'],enable_fp_fusion=config['enable_fp_fusion'])
    _COMPILED[name] = compiled
    return result


def sequential_mm(a,b,name):
    import torch
    # This diagnostic returns the same contiguous batch, including its final stack allocation/copy.
    return torch.stack([prior.hybrid_mm(a[head],b[head],name) for head in range(8)])


def reference_heads(case,plan):
    import numpy as np
    link = plan['prior_operation_audit']
    original.require(original.sha(link['path']) == link['sha256'],'Earned complete all-head reference audit')
    audit = original.read(link['path'])
    original.require(audit['all16_rank1_head_case_gates_pass'] is True
        and audit['reference_header_SHA_and_actual_operand_byte_binding_verified'] is True,'Exact prior reference generation/input binding')
    refs,bindings = [],{}
    for head in range(8):
        ref = plan['references'][case['name']][str(head)]
        case_id = 'rank1-head'+str(head)+'-'+case['name']
        original.require(ref == audit['retained_F64_references'][case_id] and ref['actual_fixture'] == case['proof']
            and ref['actual_fixture_rank'] == 1 and ref['actual_head'] == head and ref['shape'] == [7437,512]
            and ref['dtype'] == 'float64' and original.sha(ref['path']) == ref['sha256'],'Every exact bound actual-head reference reused')
        value = np.load(ref['path'],allow_pickle=False)
        original.require(value.dtype == np.float64 and value.shape == (7437,512) and np.isfinite(value).all(),'Exact finite reference array')
        refs.append(value)
        bindings[str(head)] = ref
    return refs,bindings


def summarize_heads(references,bits):
    from e2b_query_tiled_attention_readout_resume_20261008 import summarize
    original.require(len(references) == 8 and bits.shape == (8,7437,512),'Every actual head independently assessed')
    # Keep each original head's full-case RMS budget; combining heads could change that budget.
    return {str(head):summarize(references[head],bits[head]) for head in range(8)}


def all_heads_pass(metrics):
    original.require(set(metrics) == {str(h) for h in range(8)},'No failed or missing head removed')
    return all(m['coordinate_and_each_row_gates_pass'] for m in metrics.values())


def retain_outputs(case,a,b,output):
    import torch
    import numpy as np
    records = {}
    for arm,function in (('native_bmm',lambda:torch.bmm(a,b)),('batched_hybrid',lambda:batch_mm(a,b,case['name']))):
        value = function()
        original.require(value.dtype == torch.bfloat16 and value.shape == (8,7437,512)
            and value.stride() == (7437*512,512,1) and bool(torch.isfinite(value).all()),'Actual finite contiguous BF16 batch output')
        bits = value.cpu().view(torch.uint16).numpy()
        path = output/(case['name']+'-'+arm+'-BF16-bits.npy')
        with path.open('xb') as stream:np.save(stream,bits,allow_pickle=False)
        records[arm] = dict(path=str(path),sha256=original.sha(path),dtype='uint16_BF16_bits',shape=list(value.shape),
            stride=list(value.stride()),actual_heads=list(range(8)),original_capture=case['proof'],outside_timed_windows=True)
        del value,bits
    original.require(sum(p.stat().st_size for p in output.glob('*-BF16-bits.npy')) <= POLICY['BF16_output_archive_cap_bytes'],'Bounded four actual BF16 output archives')
    return records


def compiled_metadata(output):
    records = {'sequential-'+name:record for name,record in prior.compiled_metadata(output).items()}
    for name,kernel in _COMPILED.items():
        stem,links = 'batch-'+name+'-N7437',{}
        for kind,data in (('ptx',kernel.asm['ptx'].encode()),('cubin',kernel.asm['cubin'])):
            path = output/(stem+'.'+kind)
            with path.open('xb') as stream:stream.write(data)
            links[kind] = dict(path=str(path),sha256=original.sha(path),bytes=len(data))
        records[stem] = dict(n_regs=kernel.n_regs,n_spills=kernel.n_spills,shared_bytes=kernel.metadata.shared,
            compiler_hash=kernel.hash,target_arch=kernel.metadata.target.arch,num_warps=kernel.metadata.num_warps,
            source_path=str(Path(kernels.__file__)),source_sha256=original.sha(kernels.__file__),artifacts=links)
    original.require(len(records) <= 4 and sum(a['bytes'] for r in records.values() for a in r['artifacts'].values()) <= 16*2**20,'Bounded actual launched kernel artifact pairs')
    return records


def patches():
    raw = prior.original_run_source()
    start,stop = raw.index('            def native_bmm_onehead():'),raw.index('            def timing(function):')
    return [
        ('    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n',
         '    from e2b_query_tiled_attention_readout_resume_20261008 import summarize\n'
         '    import e2b_gelu_product_backward_readout_resume_20261008\n    import sft31_sdpa_fp64_reference_v1\n'
         '    import sft31_attention_tail_audit_v1\n    owned_modules = guard_owned_modules(plan)\n'
         '    write(output / "owned-module-inventory-before-arithmetic.json", owned_modules)\n'),
        ("torch.empty_strided(meta['shape'][1:], meta['stride'][1:]", "torch.empty_strided(meta['shape'], meta['stride']"),
        ("                value.copy_(stored[key])\n", "                if meta['stride'][0] == 0:\n                    value[0].copy_(stored[key])\n                else:\n                    value.copy_(stored[key])\n"),
        ("list(value.stride()) == meta['stride'][1:]", "list(value.stride()) == meta['stride']"),
        ("'Original head0 operand strides required'", "'Original actual eight-head operand strides required'"),
        ('            def native_mm():\n                return torch.mm(a, b)\n','            def native_mm():\n                return torch.bmm(a, b)\n'),
        (raw[start:stop],'            # Fixed whole-batch and sequential-head hybrid arms replace padding probes.\n\n'),
        ("            require(padding_shape(a.shape, b.shape, 8) == padding_shape(a.shape, b.shape, 16),\n"
         "                    'The observed 7437 extents give identical alignment8/16 shapes')\n",'            # Exact actual native eight-head geometry was checked at capture binding.\n'),
        ("            candidates = (('native_bmm_onehead', native_bmm_onehead), ('padding8_mm', lambda: padded(8)))\n",
         "            candidates = (('batched_hybrid', lambda: batch_mm(a,b,case['name'])),\n"
         "                          ('sequential_hybrid_control', lambda: sequential_mm(a,b,case['name'])))\n"),
        ("            screened['padding16_mm'] = dict(status='IDENTICAL_SHAPE_AND_ARITHMETIC_ALIAS', measured_arm='padding8_mm',\n"
         "                                            identical_padded_shapes=padding_shape(a.shape, b.shape, 16))\n",'            # Both measured arms allocate/materialize their complete batch output.\n'),
        ('            reference = torch.mm(a.double(), b.double())\n'
         "            require(reference.dtype == torch.float64 and bool(torch.isfinite(reference).all()), 'Fresh represented F64 contraction')\n"
         '            reference_cpu = reference.cpu().numpy()\n            del reference\n',
         '            reference_cpu,reference_bindings = reference_heads(case,plan)\n'),
        ('            reference_cpu,reference_bindings = reference_heads(case,plan)\n',
         '            reference_cpu,reference_bindings = reference_heads(case,plan)\n'
         '            retained_outputs = retain_outputs(case,a,b,output)\n'),
        ("numerical = {'captured_bmm_head0': summarize(", "numerical = {'captured_native_bmm': summarize_heads("),
        ("numerical['native_mm'] = summarize(", "numerical['native_mm'] = summarize_heads("),
        ("numerical['native_mm_repeat'] = summarize(", "numerical['native_mm_repeat'] = summarize_heads("),
        ('numerical[arm] = summarize(', 'numerical[arm] = summarize_heads('),
        ("numerical_gate=numerical[arm]['coordinate_and_each_row_gates_pass']",'numerical_gate=all_heads_pass(numerical[arm])'),
        ("original_capture=case['proof'], actual_head=0,", "original_capture=case['proof'], actual_heads=list(range(8)),"),
        ("reference='Fresh F64 torch.mm on identical represented BF16 A/B; reused for every arm of this contraction',",
         "reference='All8 previously audited F64 head references; unchanged individual head RMS budgets; no new F64 contractions',"),
        ('timing=timings, numerical=numerical, screen=screened,','timing=timings, numerical=numerical, screen=screened, reused_F64_references=reference_bindings, retained_BF16_outputs=retained_outputs,'),
        ("        write(output / 'operation-result.json', dict(schema='e2b_attention_bmm_alignment_operation_v1',",
         "        write(output / 'compiled-kernel-metadata.json', compiled_metadata(output))\n"
         "        write(output / 'operation-result.json', dict(schema='e2b_attention_bmm_alignment_batch_operation_v1',"),
        ('            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n',
         '            owned_modules_before_arithmetic=owned_modules, owned_modules_at_exit=guard_owned_modules(plan),\n'
         '            precision_flags_false_during_arithmetic_source_guarded=True, compensated_launch_configuration=CONFIG,\n'
         '            new_GPU_F64_contractions=0, CPU_F64_contractions=0, reference_reuses=16,\n'
         '            sequential_control_includes_final_stack_allocation_and_copy=True,\n'
         '            actual_uncaptured_heads_repeated=False, controlled_timing=False,\n'),
    ]


def source():
    code = prior.original_run_source()
    for before,after in patches():
        original.require(code.count(before) == 1,'Exact original batch operation seam')
        code = code.replace(before,after,1)
    code = re.sub(r'\bnative_mm\w*',lambda m:m.group().replace('native_mm','native_bmm',1),code)
    return code.replace('ratio_to_native_mm','ratio_to_native_bmm')


def inverse(code):
    code = re.sub(r'\bnative_bmm\w*',lambda m:m.group().replace('native_bmm','native_mm',1),code)
    code = code.replace('ratio_to_native_bmm','ratio_to_native_mm')
    for before,after in reversed(patches()):
        original.require(code.count(after) == 1,'Exact batch operation inverse seam')
        code = code.replace(after,before,1)
    return code


def run(plan,output):
    namespace = {**vars(original),'__file__':str(Path(__file__).resolve()),'PREP':PREP,'POLICY':POLICY,'CONFIG':CONFIG,
        'capture_cases':capture_cases,'plan_contract':plan_contract,'guard_owned_modules':prior.capture.guard_owned_modules,
        'batch_mm':batch_mm,'sequential_mm':sequential_mm,'reference_heads':reference_heads,
        'summarize_heads':summarize_heads,'all_heads_pass':all_heads_pass,'compiled_metadata':compiled_metadata,'retain_outputs':retain_outputs}
    exec(compile(source(),__file__+':original-envelope-native8-heads-reference-reuse','exec'),namespace)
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
