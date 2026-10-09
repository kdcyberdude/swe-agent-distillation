"""Tiny analytic/autograd/reference-format checks without retained tensor reads."""
import json
import os
from pathlib import Path
import resource
import struct
import subprocess
import sys
import tempfile
import time
import sft31_full_kv_reference_resume_20261008 as worker
import sft31_full_kv_readout_resume_20261008 as reader


def main():
    began=time.monotonic();assert sorted(os.sched_getaffinity(0))==[38,39];checks=[]
    def check(n,x):assert bool(x),n;checks.append(n)
    def rejects(n,call):
        try:call()
        except (ValueError,AssertionError,KeyError):checks.append(n);return
        raise AssertionError(n+' accepted')
    check('default_import_no_Torch_numpy','torch' not in sys.modules and 'numpy' not in sys.modules)
    for module in (worker,reader):
        off=subprocess.run([sys.executable,module.__file__],capture_output=True,text=True,check=True)
        check(Path(module.__file__).stem+'_default_off',json.loads(off.stdout)=={'dispatch_allowed':False,'Torch_imported':False,'arrays_read':False})
    import numpy as np
    with tempfile.TemporaryDirectory(prefix='sft31-completekv-') as temporary:
        temp=Path(temporary);file=temp/'reference.safetensors'
        arrays={n:np.zeros((1,4,2,512),dtype='<f8') for n in ('gK_reference64','gV_reference64')}
        def save():
            entries={};offset=0
            for n,a in arrays.items():entries[n]={'dtype':'F64','shape':list(a.shape),'data_offsets':[offset,offset+a.nbytes]};offset+=a.nbytes
            header=json.dumps(entries).encode();header+=b' '*((-len(header))%8)
            with file.open('wb') as f:
                f.write(struct.pack('<Q',len(header)));f.write(header)
                for a in arrays.values():f.write(a.tobytes())
        save();check('full_F64_shapes_payload_finite_headers',len(reader.reference_proof(file,2))==2)
        arrays['gK_reference64'][0,0,0,0]=np.inf;save();rejects('F64_nonfinite_rejected',lambda:reader.reference_proof(file,2))
        policy={'bf16_ulp_multiplier':1.5,'global_rms_allowance':1e-6,'row_rmse_multiplier':.0045}
        reference=np.full((4,2,512),.5);reference[:,0]=0;anchor=float(np.sqrt(np.mean(reference**2)))
        report,_,_=reader.metrics(reference,reference.copy(),anchor,policy)
        check('all_keys_features_fixed_policy_exact_pass',report['element_budget_pass'] and report['row_budget_pass'] and report['assessed_elements']==4096)
        altered=reference.copy();altered[3,1,511]+=.015625;report,mask,rows=reader.metrics(reference,altered,anchor,policy)
        check('last_KV_lastkey_lastfeature_failure_retained',report['element_violations']==1 and bool(mask[3,1,511]))
        altered=reference.copy();altered[0,0,0]=2**-133;report,_,_=reader.metrics(reference,altered,anchor,policy)
        check('zero_reference_row_budget_unrelaxed',report['zero_reference_row_violations']==1)
        from sft31_sdpa_fp64_reference_v1 import rounding
        _,bits,_=rounding(np.array([1.00390625+2**-40]));check('direct_F64_BF16_avoids_F32_double_rounding',int(bits[0])==0x3f81)
    import torch
    torch.set_num_threads(2);torch.manual_seed(51)
    for length in (1,5,7):
        q=torch.randn(1,8,length,7,dtype=torch.bfloat16).double().requires_grad_()
        k=torch.randn(1,1,length,7,dtype=torch.bfloat16).double().requires_grad_()
        v=torch.randn(1,1,length,7,dtype=torch.bfloat16).double().requires_grad_()
        incoming=torch.randn(1,8,length,7,dtype=torch.bfloat16).double()
        allowed=torch.arange(length)[None,:]<=torch.arange(length)[:,None]
        score=q@k.transpose(-1,-2);p=torch.softmax(score.masked_fill(~allowed,-float('inf')),-1)
        out=p@v;expected=torch.autograd.grad(out,(q,k,v),incoming)
        coordinates=[(output,key,feature) for output in ('gK','gV') for key in sorted({0,length-1}) for feature in (0,6)]
        for tile in (1,3,64):
            gk,gv,terms,witness=worker.one_kv_reference(torch,q.detach(),k.detach(),v.detach(),incoming,tile,coordinates)
            check(f'T{length}_tile{tile}_all_shared_GQA_gK_vs_F64_autograd',torch.allclose(gk,expected[1],rtol=1e-11,atol=1e-12))
            check(f'T{length}_tile{tile}_all_shared_GQA_gV_vs_F64_autograd',torch.allclose(gv,expected[2],rtol=1e-11,atol=1e-12))
            check(f'T{length}_tile{tile}_causal_singleton_and_tail_geometry',witness['probability_mask_and_finite'] and witness['query0_dS_exact_zero'] and witness['tiles']==2*((length+tile-1)//tile))
            for (output,key,feature),items in terms.items():
                import math
                value=float((gk if output=='gK' else gv)[0,0,key,feature]);absolute=math.fsum(abs(x) for x in items)
                operations=len(items)+witness['tiles']+8;u=2**-53;bound=8*(operations*u/(1-operations*u))*absolute
                assert abs(value-math.fsum(items))<=bound
            check(f'T{length}_tile{tile}_conditional_final_F64_fsum_bound',True)
            if length==1:check(f'T1_tile{tile}_gK_zero_gV_all8incoming_exact',bool((gk==0).all()) and torch.equal(gv,incoming.sum(1,keepdim=True)))
            else:check(f'T{length}_tile{tile}_key0_receives_laterquery_contributions',bool((gk[:,:,0]!=0).any()))
    check('no_CUDA_or_capture_array_execution',not torch.cuda.is_initialized() and q.device.type=='cpu')
    elapsed=time.monotonic()-began;rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    check('bounded2threads_2GiB_120s',elapsed<=120 and rss<=2*2**30)
    result={'schema':'sft31_full_KV_reference_CPU_source_proof_v1','status':'PASS','checks':checks,'check_count':len(checks),
        'worker_sha256':worker.sha(worker.__file__),'reader_sha256':worker.sha(reader.__file__),'proof_source_sha256':worker.sha(__file__),
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'GPU_calls':0,
        'CUDA_initialized':torch.cuda.is_initialized(),'actual_retained_inputs_or_new_gK_gV_errors_read':False,
        'scope':'Tiny BF16representedinputs promotedF64, independent idealsoftmax autograd complete sharedGQA8 gK/gV versus tiledanalytic reference on singleton/unequal tails; sourcepredicate/finalcontraction/format/directRNE/gate checks. CPU stand-in does not qualify GPU-F64 implementation or actual native/candidate gradients. Unit numerical bounds are synthetic tests only, realpolicy unchanged.'}
    path=worker.HERE/'sft31-full-kv-reference-resume-20261008-CPU-proof-v1.json';worker.write(path,result)
    print(json.dumps({'checks':len(checks),'wall_seconds':elapsed,'peak_RSS_bytes':rss,'sha256':worker.sha(path)}))


if __name__=='__main__':main()
