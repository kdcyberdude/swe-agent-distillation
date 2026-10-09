"""Default-off whole-attention native-backward regression; saved QK refs reused."""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path[:0]=[str(HERE),str(HERE.parent),str(ROOT/'benchmarks/gpu_setup')]
import e2b_global_triangular_qk_operation_resume_20261008_v2 as original
require,sha,read,write,N=original.require,original.sha,original.read,original.write,original.N


def contract(prep,plan):
    require(prep['default_off'] and not prep['dispatch_allowed'] and not plan['default_off'] and plan['dispatch_allowed'] and plan['hold_reason'] is None
        and set(plan)-set(prep)=={'root_source_admission','qualified_QK_audit'},'Explicit root admission and earned independent QK audit required')
    for k,v in prep.items():
        if k not in ('default_off','dispatch_allowed','hold_reason','source_sha256'):require(plan[k]==v,'Protected VJP contract changed:'+k)
    require(all(plan['source_sha256'].get(p)==h for p,h in prep['source_sha256'].items()),'Original VJP sources changed')
    for key in ('root_source_admission','qualified_QK_audit'):
        link=plan[key];require(set(link)=={'path','sha256'} and plan['source_sha256'].get(link['path'])==link['sha256'] and sha(link['path'])==link['sha256'],'Pinned '+key+' required')


def pair_by_dscore_role(calls):
    require(len(calls)==2 and {row.get('actual_dScore_operand') for row in calls}=={'A','B'},
            'Exactly one actual dScore-left dQ and one dScore-right dK contraction required')
    return {('dQ' if row['actual_dScore_operand']=='A' else 'dK_transposed'):row for row in calls}


def full_metric(reference,bits):
    import numpy as np
    from e2b_global_triangular_qk_numerics_resume_20261008_v1 import source
    namespace=dict(np=np,ast=ast,math=math,HERE=HERE,require=require)
    exec(compile(source()[0],'original-unchanged-full-VJP-metric','exec'),namespace)
    return namespace['summarize'](reference,bits)


def attention_source():
    path=HERE.parent/'fused_softmax.py';raw=path.read_text();node=next(n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='attention')
    before=ast.get_source_segment(raw,node);old='scores = torch.matmul(query, key.transpose(2, 3))';new='scores = _scores(query, key)'
    require(before.count(old)==1,'Unique original QK seam required');after=before.replace(old,new)
    require(after.replace(new,old)==before,'Original entire attention-frame source inverse differs');return before,after


def run(plan_path,output):
    began=time.monotonic();plan=read(plan_path);prep=read(plan['preparation']);contract(prep,plan)
    index=plan['resource']['physical_GPU'];uuid=plan['resource']['UUID'];cap=plan['resource']['capability']
    require(os.environ.get('CUDA_VISIBLE_DEVICES')==uuid and len(os.sched_getaffinity(0))==1 and not output.exists(),'Exact leased card/oneCPU/fresh output required')
    output.mkdir();write(output/'executed-plan.json',plan)
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Whole attention VJP180s')));signal.setitimer(signal.ITIMER_REAL,180)
    result=dict(completed=False,error=None,full_attention_VJP_qualified=False,training_quality_qualified=False,automatic_promotion=False,
        native_forward_graph_retained_for_numerical_diagnostic=False,controlled_whole_attention_speed=False)
    flags=[];previous=[];torch=None;retained=[]
    try:
        for p,h in plan['source_sha256'].items():require(sha(p)==h,'Frozen source changed:'+p)
        audit=read(plan['qualified_QK_audit']['path']);require(audit['status']=='ACTUAL_ALL8_ACTIVE_QK_AND_SOURCE_PASS' and audit['all8_candidate_active_QK_strict_pass'] is True
            and audit['fixture']['sha256']==plan['fixture_sha256'] and audit['policy']==original.POLICY,'Actual original independent all8 QK contract required')
        from e2b_actor_density_v1 import inherited_leases,LAB,sample
        from e2b_owner_snapshot_v2 import check_owners
        leases=inherited_leases((index,));baseline=sample(LAB);base_used=baseline['gpus'][index]['memory_mib']
        require(all(o['type']=='G' for o in baseline['gpus'][index]['owners']),'Foreign compute owner before VJP')
        def gate():
            snapshot,_=check_owners(os.getpid(),(index,),baseline,output)
            require(snapshot['gpus'][index]['memory_mib']-base_used<=12288 and resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=16*2**30
                and time.monotonic()-began<=180,'Declared12GiB GPU/16GiB RAM/180s envelope exceeded')
        original.owned_sources(plan)
        fixture=original.qualify_fixture(plan,output);require(fixture['sha256']==plan['fixture_sha256'],'Earned actual fixture bytes changed')
        import numpy as np
        import torch as torch_module
        torch=torch_module
        from safetensors.torch import load_file
        import fused_softmax
        import softmax_backward
        from e2b_global_triangular_qk_kernel_resume_20261008_v1 import triangular_qk
        from e2b_global_triangular_qk_numerics_resume_20261008_v1 import summarize
        torch.set_num_threads(1);torch.set_num_interop_threads(1)
        require(torch.__version__==plan['vendor_versions']['torch'] and torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
            and list(torch.cuda.get_device_capability(0))==cap and torch.cuda.device_count()==1,'Pinned Torch and declared capability required')
        torch.cuda.set_per_process_memory_fraction(11*2**30/torch.cuda.get_device_properties(0).total_memory)
        flags=[(torch.backends.cuda.matmul,'allow_tf32'),(torch.backends.cudnn,'allow_tf32'),(torch.backends.cuda.matmul,'allow_bf16_reduced_precision_reduction'),(torch.backends.cuda.matmul,'allow_fp16_reduced_precision_reduction')]
        previous=[getattr(o,k) for o,k in flags]
        for o,k in flags:setattr(o,k,False)
        native_library=original.library(plan['native_library'],'e2b_softmax_backward')
        forward_library=original.library(plan['forward_library'],'e2b_softmax_resource_head_interleave_resume_20261008') if cap==[12,0] else native_library
        class Proxy:
            forward_recompute=staticmethod(forward_library.forward_recompute)
            backward_recompute=staticmethod(native_library.backward_recompute)
        previous_extension=softmax_backward.extension;softmax_backward.extension=lambda:Proxy
        try:
            stored=load_file(plan['fixture']['path'],device='cpu')
            q=torch.empty_strided((1,8,N,512),tuple(plan['fixture']['query_stride']),device='cuda',dtype=torch.bfloat16);q.copy_(stored['query']);q.requires_grad_(True)
            k=stored['key'].cuda().requires_grad_(True);v=stored['value'].cuda().requires_grad_(True);mask=stored['mask'].cuda();go=stored['upstream_gradient'].cuda();del stored
            require(list(q.stride())==plan['fixture']['query_stride'],'Original actual query stride required')
            captures={};compiled={};ledger=[];phase=['setup'];diagnostics=[True];scopes={}
            from torch.utils._python_dispatch import TorchDispatchMode
            def meta(value):return dict(shape=list(value.shape),stride=list(value.stride()),dtype=str(value.dtype))
            class Mode(TorchDispatchMode):
                def __torch_dispatch__(self,func,types_,args=(),kwargs=None):
                    value=func(*args,**(kwargs or {}))
                    if str(func)=='aten.bmm.default':
                        row=dict(arm=arm,phase=phase[0],op=str(func),A=meta(args[0]),B=meta(args[1]),output=meta(value))
                        incoming=captures.get(arm+'.dScore')
                        if incoming is not None:
                            for position,label in ((0,'A'),(1,'B')):
                                if args[position].data_ptr()==incoming.data_ptr():row['actual_dScore_operand']=label
                        ledger.append(row)
                    elif str(func)=='aten.sum.dim_IntList':
                        ledger.append(dict(arm=arm,phase=phase[0],op=str(func),input=meta(args[0]),dimensions=list(args[1]),output=meta(value)))
                    return value
            class NativeBackwardQK(torch.autograd.Function):
                @staticmethod
                def forward(ctx,query,key):
                    ctx.save_for_backward(query,key)
                    return selected_score(query,key)
                @staticmethod
                def backward(ctx,incoming):
                    query,key=ctx.saved_tensors
                    require(incoming.dtype==torch.bfloat16 and list(incoming.shape)==[1,8,N,N], 'Unchanged represented dense native dScore required')
                    gradient=incoming.reshape(8,N,N)
                    q3=query.reshape(8,N,512);k3=key.reshape(8,N,512)
                    gq=torch.bmm(gradient,k3).reshape(query.shape)
                    gkt=torch.bmm(q3.transpose(1,2),gradient)
                    # Original repeat_kv autograd, outside this Function, still
                    # reduces per-head K gradients to the original shared K.
                    gkey=gkt.transpose(1,2).reshape(key.shape)
                    return gq,gkey
            def selected_score(query,key):
                require(list(query.shape)==[1,8,N,512] and list(key.shape)==[1,8,N,512] and key.stride(1)==0,'True8 Q/shared repeated K required')
                result=torch.empty((1,8,N,N),device='cuda',dtype=torch.bfloat16)
                handle=triangular_qk[((N+63)//64,(N+63)//64,8)](query[0],key[0,0],result[0],N,*query[0].stride(),*key[0,0].stride(),num_warps=4,num_stages=2,enable_fp_fusion=False)
                compiled['handle']=handle;return result
            def helper(arm):
                def scores(query,key):
                    value=torch.matmul(query,key.transpose(2,3)) if arm=='native' else NativeBackwardQK.apply(query,key)
                    if diagnostics[0]:
                        captures[arm+'.scores']=value.detach()
                        value.register_hook(lambda incoming:captures.__setitem__(arm+'.dScore',incoming.detach()))
                    return value
                return scores
            source=attention_source()[1];outputs={}
            for arm in ('native','candidate'):
                scope={**vars(fused_softmax),'_scores':helper(arm)};exec(compile(source,'original-full-attention-QK-substitution','exec'),scope);scopes[arm]=scope
                with Mode():
                    phase[0]='forward'
                    y,p=scope['attention'](types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.,dropout=0.,softcap=None,recompute=True)
                    phase[0]='backward'
                    gq,gk,gv=torch.autograd.grad(y,(q,k,v),grad_outputs=go)
                outputs[arm]={name:value.detach().cpu() for name,value in zip(('Y','gQ','gK','gV'),(y,gq,gk,gv))}
                require(all(value.dtype==torch.bfloat16 and bool(torch.isfinite(value).all()) for value in outputs[arm].values()),'Finite native/candidate full-frame BF16 outputs required')
                del y,p,gq,gk,gv;gate()
            score_equal=True
            for row in range(N):
                score_equal &= torch.equal(captures['native.scores'][:,:,row,:row+1].view(torch.int16),captures['candidate.scores'][:,:,row,:row+1].view(torch.int16))
                require(not bool(torch.any(captures['candidate.scores'][:,:,row,row+1:].view(torch.int16)))
                    and not bool(torch.any(captures['native.dScore'][:,:,row,row+1:]))
                    and not bool(torch.any(captures['candidate.dScore'][:,:,row,row+1:])),'Future candidate score positive zero and native incoming gradient numerical zero required')
            exact={name:torch.equal(outputs['native'][name].view(torch.int16),outputs['candidate'][name].view(torch.int16)) for name in ('Y','gQ','gK','gV')}
            incoming_equal=torch.equal(captures['native.dScore'].view(torch.int16),captures['candidate.dScore'].view(torch.int16))
            result.update(actual_ATen_call_ledger=ledger,active_score_bytes_exact_diagnostic=bool(score_equal),full_frame_bytes_exact_diagnostic=exact,
                          full_incoming_dScore_bytes_exact_diagnostic=incoming_equal)
            for arm,entries in outputs.items():
                for name,value in entries.items():
                    path=output/(arm+'-'+name+'-BF16.npy');np.save(path,value.view(torch.uint16).numpy(),allow_pickle=False)
                    retained.append(dict(path=str(path),sha256=sha(path),bytes=path.stat().st_size,role=arm+'.'+name))
            prior_link=plan['previous_frame_result'];require(sha(prior_link['path'])==prior_link['sha256'],'Actual prior native-frame result changed')
            prior=read(prior_link['path'])
            require(prior['completed'] is True and prior['physical_GPU']==index and prior['capability']==cap and prior['new_F64_QK_GEMMs']==0,
                    'Same actual architecture and original full QK references required')
            qk_metrics=prior['QK_metrics']
            qk_backward={}
            for arm in ('native','candidate'):
                calls=[{k:v for k,v in row.items() if k not in ('arm','phase')} for row in ledger
                       if row['arm']==arm and row['phase']=='backward' and row['op']=='aten.bmm.default' and row.get('actual_dScore_operand')]
                qk_backward[arm]=calls
            result['QK_backward_native_candidate_call_metadata']=qk_backward
            ledger_path=output/'actual-QK-backward-call-ledger.json'
            write(ledger_path,dict(actual_ATen_call_ledger=ledger,QK_backward_native_candidate_call_metadata=qk_backward))
            result['retained_call_ledger']=dict(path=str(ledger_path),sha256=sha(ledger_path),bytes=ledger_path.stat().st_size)
            paired={arm:pair_by_dscore_role(calls) for arm,calls in qk_backward.items()}
            result['QK_backward_metadata_paired_by_actual_dScore_role']=paired
            require(paired['native']==paired['candidate'],'Actual role-paired native/candidate QK backward shapes/strides/dtypes differ')
            counts={arm:sum(row['arm']==arm and row['phase']=='forward' and row['op']=='aten.bmm.default' for row in ledger) for arm in ('native','candidate')}
            require(counts=={'native':2,'candidate':1},'Candidate must remove native forward QK BMM and retain native AV')
            del captures;diagnostics[0]=False;timings={}
            def timed(function):
                for _ in range(3):
                    values=function();torch.cuda.synchronize();del values
                samples=[]
                for _ in range(3):
                    torch.cuda.synchronize();started=time.perf_counter();values=function();torch.cuda.synchronize()
                    samples.append((time.perf_counter()-started)*1000);del values
                return dict(samples_ms=samples,median_ms=sorted(samples)[1],all_output_and_gradient_allocation_included=True,dispatch_ledger_disabled=True)
            for timed_arm in ('native','candidate'):
                fn=scopes[timed_arm]['attention']
                def frame(fn=fn):
                    y,p=fn(types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.,dropout=0.,softcap=None,recompute=True)
                    gradients=torch.autograd.grad(y,(q,k,v),grad_outputs=go)
                    return y,gradients
                timings[timed_arm]=timed(frame)
            result.update(actual_ATen_call_ledger=ledger,QK_backward_native_candidate_call_metadata=qk_backward,forward_BMM_counts=counts,whole_attention_FW_plus_VJP_timing=timings,ratio_to_native=timings['candidate']['median_ms']/timings['native']['median_ms'],QK_numeric_reused_unchanged_source_same_inputs=True,active_score_bytes_exact_diagnostic=bool(score_equal),full_frame_bytes_exact_diagnostic=exact,
                full_incoming_dScore_bytes_exact_diagnostic=incoming_equal,QK_metrics=qk_metrics,
                unchanged_native_attention_backward_regression_pass=all(exact.values()) and incoming_equal and score_equal,
                full_F64_VJP_status='NOT_REQUIRED_FOR_EARNED_BYTE_PRESERVING_NATIVE_FRAME' if all(exact.values()) and incoming_equal and score_equal else 'ARITHMETIC_CHANGED_FULL_F64_VJP_REQUIRED_HELD',
                original_full_QK_F64_references_reused=True,new_F64_QK_GEMMs=0,full_attention_VJP_qualified=False)
            handle=compiled['handle'];artifacts={}
            for kind,data in (('ptx',handle.asm['ptx'].encode()),('cubin',handle.asm['cubin'])):
                path=output/('whole-vjp-triangular64.'+kind);path.write_bytes(data);artifacts[kind]=dict(path=str(path),sha256=sha(path),bytes=len(data))
            result.update(compiled_kernel=dict(n_regs=handle.n_regs,n_spills=handle.n_spills,shared=handle.metadata.shared,artifacts=artifacts),
                actual_owned_sources=original.owned_sources(plan),completed=True,retained_arrays=retained,
                current_AV48_training_provenance=False,historical_fixture_owner_source_gap_retained=True,
                physical_GPU=index,UUID=uuid,capability=cap,forward_library='interleave_SM120' if cap==[12,0] else 'original_native_SM89',
                attention_backward_native=True,softmax_extension_restored_after_scope=True)
            gate()
        finally:softmax_backward.extension=previous_extension
    except BaseException as error:result['error']=dict(type=type(error).__name__,message=str(error));raise
    finally:
        for (o,k),value in zip(flags,previous):setattr(o,k,value)
        signal.setitimer(signal.ITIMER_REAL,0)
        result.update(schema='e2b_global_triangular_QK_real_native_backward_candidate_v2',worker_sha256=sha(__file__),plan_sha256=sha(plan_path),
            CPU_affinity=sorted(os.sched_getaffinity(0)),worker_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            precision_flags_restored=all(getattr(o,k)==value for (o,k),value in zip(flags,previous)),
            peak_reserved_bytes=torch.cuda.max_memory_reserved() if torch else 0,retained_arrays=retained,
            torch_threads=torch.get_num_threads() if torch else None,torch_interop_threads=torch.get_num_interop_threads() if torch else None,
            inherited_leases=list(leases) if 'leases' in locals() else [],
            native_forward_library_selector_restored=softmax_backward.extension is previous_extension if 'previous_extension' in locals() else False)
        write(output/'whole-vjp-result.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--plan',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if not args.run:print('{"dispatch_allowed":false,"GPU_framework_calls":0}')
    else:require(args.plan and args.output,'Actual root plan/fresh output required');run(args.plan,args.output)
