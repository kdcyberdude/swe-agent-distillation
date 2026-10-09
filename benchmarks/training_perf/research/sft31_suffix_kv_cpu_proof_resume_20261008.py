"""Tiny CPU suffix calculus/geometry/aggregation checks; no retained tensors."""
import ast
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import sft31_suffix_kv_operation_resume_20261008 as worker
import sft31_suffix_kv_readout_resume_20261008 as reader
import sft31_suffix_kv_kernel_resume_20261008 as kernel


def main():
    began = time.monotonic(); assert sorted(os.sched_getaffinity(0)) == [38,39]; checks = []
    def check(n,value): assert bool(value),n; checks.append(n)
    check('default_import_no_framework','torch' not in sys.modules and 'numpy' not in sys.modules)
    for module in (worker,reader):
        done = subprocess.run([sys.executable,module.__file__],capture_output=True,text=True,check=True)
        check(Path(module.__file__).stem+'_default_off',json.loads(done.stdout) ==
            {'dispatch_allowed':False,'Torch_imported':False,'arrays_read':False})
    check('export_geometry_complete48arrays',len(reader.expected_shapes()) == 48)
    source = Path(kernel.__file__).read_text(); tree = ast.parse(source)
    check('kernel_no_framework_at_module_scope',not any(isinstance(n,(ast.Import,ast.ImportFrom)) for n in tree.body))
    check('native_delta_contiguous_transpose_source_order',
        'saved_incoming.transpose(1, 2).contiguous()' in source and
        '(native_go.float() * native_y.float()).sum(-1).transpose(-2, -1).contiguous()' in source)
    check('no_observed_coordinate_or_singleton_patch',not any(isinstance(n,ast.Constant) and n.value in (1283,1786,2033,377,273) for n in ast.walk(tree)))
    import numpy as np
    from sft31_sdpa_fp64_reference_v1 import rounding
    a = np.array([1.00390625],dtype=np.float32); b = np.array([2**-40],dtype=np.float32)
    f32,bits32 = reader.sum_and_cast(a,b,np.float32); f64,bits64 = reader.sum_and_cast(a,b,np.float64)
    check('only_final_shared_sum_precision_ablation',int(bits32[0]) == 0x3f80 and int(bits64[0]) == 0x3f81)
    check('F64_sum_promotes_same_F32_operands',f64[0] == float(a[0])+float(b[0]))
    policy = {'bf16_ulp_multiplier':1.5,'global_rms_allowance':1e-6,'row_rmse_multiplier':.0045}
    reference = np.full((1,2,512),.5); report,_,_ = reader.metrics(reference,reference.copy(),.9,policy)
    check('subset_keeps_original_global_anchor',report['reference_global_RMS_anchor'] == .9 and report['element_budget_pass'])
    reference[:,0] = 0; actual = reference.copy(); actual[0,0,0] = 2**-133
    report,_,_ = reader.metrics(reference,actual,.9,policy)
    check('zero_reference_row_has_zero_unrelaxed_budget',report['zero_reference_row_violations'] == 1)
    check('directF64_rounding_prevents_double_round',int(rounding(np.array([1.00390625+2**-40]))[1][0]) == 0x3f81)
    import torch
    torch.set_num_threads(2); torch.set_num_interop_threads(1); torch.manual_seed(83)
    for length,start in ((1,0),(5,2),(7,3)):
        q0 = (torch.randn(1,8,length,7)*.25).to(torch.bfloat16)
        k0 = (torch.randn(1,1,length,7)*.25).to(torch.bfloat16)
        v0 = (torch.randn(1,1,length,7)*.25).to(torch.bfloat16)
        go0 = (torch.randn(1,8,length,7)*.25).to(torch.bfloat16)
        q,k,v = [x.double().requires_grad_() for x in (q0,k0,v0)]
        causal = torch.arange(length)[None,:] <= torch.arange(length)[:,None]
        p64 = torch.softmax((q@k.transpose(-1,-2)).masked_fill(~causal,-float('inf')),-1)
        ideal = p64@v; refs = torch.autograd.grad(ideal,(q,k,v),go0.double())
        pieces = []
        for h in (4,0):
            qq = q0[:,h:h+4,start:]; kk = k0.float(); vv = v0.float(); go = go0[:,h:h+4,start:]
            allowed = torch.arange(length)[None,:] <= torch.arange(start,length)[:,None]
            pp = torch.softmax((qq.float()@kk.transpose(-1,-2)).masked_fill(~allowed,-float('inf')),-1)
            yy = pp@vv; out = kernel.partials(torch,qq,kk,vv,go,yy,go.float(),start,0,start)
            pieces.append(out)
            check(f'T{length}_gang{h}_absolute_causal_mask_tails',bool((out['probability_F32'][...,~allowed] == 0).all()))
            check(f'T{length}_gang{h}_incoming_saved_delta_shape',out['saved_output_delta_F32'].shape == (1,4,length-start,1))
            check(f'T{length}_gang{h}_no_nonfinite',all(bool(torch.isfinite(x).all()) for x in out.values()))
        for d in ('probability','saved_output'):
            for o,ref in (('gK',refs[1]),('gV',refs[2])):
                parts = [p[d+'_'+o+'_partial_F32'] for p in pieces]
                total = kernel.shared_sum(torch,*parts,torch.float32)
                check(f'T{length}_{d}_{o}_latekey_all8heads_vs_F64_autograd',
                    torch.allclose(total.double(),ref[:,:,start:],rtol=4e-5,atol=2e-7))
                independent,bits = reader.sum_and_cast(*(x.numpy() for x in parts),np.float32)
                check(f'T{length}_{d}_{o}_CPU_original_order_and_BF16_cast',
                    np.array_equal(independent.view(np.uint32),total.numpy().view(np.uint32)) and
                    np.array_equal(bits,total.to(torch.bfloat16).view(torch.uint16).numpy()))
        if length == 1: check('singleton_generic_probability_and_saved_delta_gK_zero',
            all(bool((p[d+'_gK_partial_F32'] == 0).all()) for p in pieces for d in ('probability','saved_output')))
        else:
            early = go0.double().clone(); early[:,:,start:] = 0
            q,k,v = [x.double().requires_grad_() for x in (q0,k0,v0)]
            out = torch.softmax((q@k.transpose(-1,-2)).masked_fill(~causal,-float('inf')),-1)@v
            gradients = torch.autograd.grad(out,(k,v),early)
            check(f'T{length}_prefix_queries_cannot_contribute_to_late_KV',all(bool((x[:,:,start:] == 0).all()) for x in gradients))
    check('CPU_only_no_CUDA_initialized',not torch.cuda.is_initialized() and qq.device.type == 'cpu')
    elapsed = time.monotonic()-began; rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check('bounded_2CPU_2GiB120s',elapsed <= 120 and rss <= 2*2**30)
    result = {'schema':'sft31_suffix_KV_CPU_source_math_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'worker_sha256':worker.sha(worker.__file__),'kernel_sha256':worker.sha(kernel.__file__),'reader_sha256':worker.sha(reader.__file__),
        'proof_source_sha256':worker.sha(__file__),'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':elapsed,'peak_RSS_bytes':rss,
        'GPU_calls':0,'CUDA_initialized':False,'actual_retained_tensor_or_new_errors_read':False,
        'scope':'Tiny CPU BF16 represented inputs, independent F64 causal autograd, full GQA8 and unequal suffix geometry; synthetic FP32 allclose bounds are unit-test bounds only and do not alter frozen actual numerical policy. No native efficient SDPA GPU, saved actual context, real fixture or full VJP qualification.'}
    path = worker.HERE/'sft31-suffix-kv-resume-20261008-CPU-proof-v1.json'; worker.write(path,result)
    print(json.dumps({'check_count':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'report_sha256':worker.sha(path)}))


if __name__ == '__main__': main()
