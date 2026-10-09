"""Seal real triangle-forward/native-bmm-backward candidate; no GPU calls."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2];sys.path.insert(0,str(HERE))
from e2b_global_triangular_qk_operation_resume_20261008_v2 import require,sha,read,write
OLD=HERE/'e2b_global_triangular_qk_vjp_operation_resume_20261008_v1.py'
STEM='e2b_global_triangular_qk_native_backward_';WORKER=HERE/(STEM+'operation_resume_20261008_v1.py')
PROOF=HERE/(STEM+'source_proof_resume_20261008_v1.json')


def ref(path):return dict(path=str(path),sha256=sha(path))


def transformed():
    before=OLD.read_text()
    old_class="""            class SubstituteScores(torch.autograd.Function):
                @staticmethod
                def forward(ctx,native_scores,selected_scores):return selected_scores
                @staticmethod
                def backward(ctx,incoming):return incoming,None"""
    new_class="""            class NativeBackwardQK(torch.autograd.Function):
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
                    return gq,gkey"""
    old_metrics="""            qk_metrics=[]
            for head in range(8):
                link=plan['QK_references'][head];require(sha(link['path'])==link['sha256'],'Original saved represented QK reference changed')
                ref=np.load(link['path'],mmap_mode='r',allow_pickle=False)
                metrics={arm:summarize(ref,captures[arm+'.scores'][0,head].cpu().view(torch.uint16).numpy()) for arm in ('native','candidate')}
                qk_metrics.append(dict(head=head,metrics=metrics));del ref"""
    new_metrics="""            prior_link=plan['previous_frame_result'];require(sha(prior_link['path'])==prior_link['sha256'],'Actual prior native-frame result changed')
            prior=read(prior_link['path'])
            require(prior['completed'] is True and prior['physical_GPU']==index and prior['capability']==cap and prior['new_F64_QK_GEMMs']==0,
                    'Same actual architecture and original full QK references required')
            qk_metrics=prior['QK_metrics']
            qk_backward={}
            for arm in ('native','candidate'):
                calls=[{k:v for k,v in row.items() if k not in ('arm','phase')} for row in ledger
                       if row['arm']==arm and row['phase']=='backward' and row['op']=='aten.bmm.default' and row.get('actual_dScore_operand')]
                require(len(calls)==2,'Exactly two native dense QK backward contractions required')
                qk_backward[arm]=calls
            require(qk_backward['native']==qk_backward['candidate'],'Actual native/candidate QK backward shapes/strides/dtypes differ')
            counts={arm:sum(row['arm']==arm and row['phase']=='forward' and row['op']=='aten.bmm.default' for row in ledger) for arm in ('native','candidate')}
            require(counts=={'native':2,'candidate':1},'Candidate must remove native forward QK BMM and retain native AV')"""
    old_capture="""                    dense=torch.matmul(query,key.transpose(2,3))
                    value=dense if arm=='native' else SubstituteScores.apply(dense,selected_score(query,key))
                    captures[arm+'.scores']=value.detach()
                    value.register_hook(lambda incoming:captures.__setitem__(arm+'.dScore',incoming.detach()))"""
    new_capture="""                    value=torch.matmul(query,key.transpose(2,3)) if arm=='native' else NativeBackwardQK.apply(query,key)
                    if diagnostics[0]:
                        captures[arm+'.scores']=value.detach()
                        value.register_hook(lambda incoming:captures.__setitem__(arm+'.dScore',incoming.detach()))"""
    old_eval="""                y,p=scope['attention'](types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.,dropout=0.,softcap=None,recompute=True)
                gq,gk,gv=torch.autograd.grad(y,(q,k,v),grad_outputs=go)"""
    new_eval="""                with Mode():
                    phase[0]='forward'
                    y,p=scope['attention'](types.SimpleNamespace(num_key_value_groups=8),q,k,v,mask,scaling=1.,dropout=0.,softcap=None,recompute=True)
                    phase[0]='backward'
                    gq,gk,gv=torch.autograd.grad(y,(q,k,v),grad_outputs=go)"""
    old_state='            captures={};compiled={}'
    new_state="""            captures={};compiled={};ledger=[];phase=['setup'];diagnostics=[True];scopes={}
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
                    return value"""
    old_delete='            del captures'
    new_delete="""            del captures;diagnostics[0]=False;timings={}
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
                timings[timed_arm]=timed(frame)"""
    patches=[(old_class,new_class),(old_metrics,new_metrics),(old_capture,new_capture),(old_eval,new_eval),(old_state,new_state),(old_delete,new_delete),
        ("scope={**vars(fused_softmax),'_scores':helper(arm)};exec(compile(source,'original-full-attention-QK-substitution','exec'),scope)","scope={**vars(fused_softmax),'_scores':helper(arm)};exec(compile(source,'original-full-attention-QK-substitution','exec'),scope);scopes[arm]=scope"),
        ('native_forward_graph_retained_for_numerical_diagnostic=True','native_forward_graph_retained_for_numerical_diagnostic=False'),
        ("result.update(active_score_bytes_exact_diagnostic=bool(score_equal)","result.update(actual_ATen_call_ledger=ledger,QK_backward_native_candidate_call_metadata=qk_backward,forward_BMM_counts=counts,whole_attention_FW_plus_VJP_timing=timings,ratio_to_native=timings['candidate']['median_ms']/timings['native']['median_ms'],QK_numeric_reused_unchanged_source_same_inputs=True,active_score_bytes_exact_diagnostic=bool(score_equal)"),
        ("schema='e2b_global_triangular_QK_whole_native_VJP_regression_v1'","schema='e2b_global_triangular_QK_real_native_backward_candidate_v1'")]
    after=before
    for old,new in patches:require(after.count(old)==1,'Unique real-backward seam required:'+old[:80]);after=after.replace(old,new)
    recovered=after
    for old,new in reversed(patches):require(recovered.count(new)==1,'Unique native-backward inverse required');recovered=recovered.replace(new,old)
    require(recovered==before,'Original full-frame/source/flags/gates inverse differs');compile(after,str(WORKER),'exec')
    return before,after,patches


def main():
    began=time.monotonic();require(os.environ.get('CUDA_VISIBLE_DEVICES','')=='' and os.sched_getaffinity(0)=={44},'EmptyCUDA/sourceCPU44 required')
    require(not WORKER.exists() and not PROOF.exists(),'New immutable worker/proof required')
    before,after,patches=transformed()
    with WORKER.open('x') as stream:stream.write(after)
    proof=dict(status='SOURCE_ONLY_REAL_NATIVE_BACKWARD_CANDIDATE_READY',qualified_original_native_frame_source=ref(OLD),real_candidate_source=ref(WORKER),
        whole_source_inverse_exact=True,source_seam_count=len(patches),native_forward_QK_eliminated=True,shared_KV_gradient_reduce_autograd_source_unchanged=True,
        gradient_equations='dQ=bmm(actual dScore,Krep); per-head dK=bmm(Q.transpose(-2,-1),actual dScore).transpose(-2,-1). Original repeat_kv autograd reduces sharedK unchanged.',
        actual_runtime_positive_proof='Exactly2 backward bmm calls identified by original actual incoming dScore storage; compare native/candidate shapes/strides/dtypes/output metadata, full Y/Q/sharedK/V/dScore bytes, forward native2 BMM vs candidate1 AV BMM.',
        qualification='Any changed gradient outputs are provisional and require full FP64 VJP; exact hashes are diagnostics, not an arithmetic accuracy disqualification. No source/current-training provenance promotion.',
        new_reference_GEMMs=0,source_framework_or_payload_calls=0,
        CPU=dict(affinity=[44],math_threads=1,seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,AS_cap_bytes=128*2**20))
    write(PROOF,proof);packets=[]
    for index in (1,4):
        base_path=HERE/f'e2b_global_triangular_qk_vjp_preparation_gpu{index}_resume_20261008_v1.json';base=read(base_path)
        previous=ROOT/f'benchmarks/results/training_perf/gpu_queue/jobs/e2b_global_triangular_QK_whole_VJP_resume_20261008_gpu{index}_v1/worker/whole-vjp-result.json'
        p=read(previous);require(p['completed'] and p['full_frame_bytes_exact_diagnostic']==dict(Y=True,gQ=True,gK=True,gV=True),'Actual same architecture unchanged-native-frame result required')
        prep_path=HERE/(STEM+f'preparation_gpu{index}_resume_20261008_v1.json');mf_path=HERE/(STEM+f'manifest_preparation_gpu{index}_resume_20261008_v1.json');ap=HERE/(STEM+f'admitted_plan_gpu{index}_resume_20261008_v1.json')
        sources={**base['source_sha256'],str(WORKER):sha(WORKER),str(Path(__file__).resolve()):sha(__file__),str(PROOF):sha(PROOF),str(base_path):sha(base_path),str(previous):sha(previous)}
        prep=copy.deepcopy(base);prep.update(schema='e2b_global_triangular_QK_real_native_backward_preparation_v1',worker=str(WORKER),worker_sha256=sha(WORKER),preparation=str(prep_path),
            previous_frame_result=ref(previous),source_sha256=sources,hold_reason='Root admits real triangle-only FW/native ATen BW after earned same-input whole native-frame diagnostics',
            cost_decision='Validate exact original native bmm backward operand contracts and full Y/Q/sharedKV/dScore regression; eliminate extra native FW and measure allocation-inclusive standalone whole attention FW+VJP. Reuse existing same-input forward qualification; new gradient arithmetic differences stay held for F64 VJP.')
        write(prep_path,prep)
        mf=read(HERE/f'e2b_global_triangular_qk_vjp_manifest_preparation_gpu{index}_resume_20261008_v1.json')
        mf.update(label=f'e2b_global_triangular_QK_real_native_backward_resume_20261008_gpu{index}_v1',command=[str(ROOT/'benchmarks/.venv/bin/python'),str(WORKER),'--run','--plan',str(ap),'--output','{output}'],
            decision=prep['cost_decision'],hold_reason=prep['hold_reason'],source_sha256={**sources,str(prep_path):sha(prep_path)})
        write(mf_path,mf);packets.append(dict(physical_GPU=index,preparation=ref(prep_path),manifest=ref(mf_path),proposed_AP=str(ap)))
    require(not any(n in sys.modules for n in ('torch','numpy','triton','safetensors')),'Source prep imported framework')
    print(json.dumps(dict(packets=packets,proof=ref(PROOF),CPU_seconds=time.monotonic()-began,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))


if __name__=='__main__':main()
