"""Actual current metadata/namespace/primitive contracts; stdlib only."""
import copy
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
from types import SimpleNamespace as S

worker=__import__('baseline32k-small-sft-window32k-diagnostic-worker-v1')
controller=__import__('baseline32k-small-sft-window32k-diagnostic-controller-v1')
builder=__import__('baseline32k-small-sft-window32k-diagnostic-PREP-build-v1')


def prove():
    worker.require(os.sched_getaffinity(0)=={43} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU43/no CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(30)
    began=time.monotonic();checks=[]
    def check(value,label):worker.require(value,label);checks.append(label)
    prep=builder.build();plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual protected current fixture/policy/flags/resources metadata gate, RAM only')
    mutations=0
    for field in ('cost','policy','execution','fixture_header'):
        for key in plan[field]:
            bad=copy.deepcopy(plan);bad[field][key]='MUTATED'
            try:worker.validate_plan(prep,bad)
            except ValueError:mutations+=1
            else:raise AssertionError('Protected current plan mutation accepted')
    for name in ('admission','queue_sources','identity_gate'):
        function=getattr(worker,name)
        check(function.__code__ is getattr(worker.old.old,name).__code__
            and function.__globals__['AP']==worker.AP and function.__globals__['PREP']==worker.PREP
            and function.__globals__['ENTRY']==worker.ENTRY,'Actual original7FD '+name+' and new private paths')
    check(worker.run.source_inverse_verified and controller.main.source_inverse_verified
        and worker.operation.create_S1.source_inverse_verified,'Whole original worker/controller/windowS1 source inverses')
    check(controller.main.__globals__['WORKER']==worker.ENTRY
        and controller.main.__globals__['worker'] is worker
        and controller.root_identity.__globals__['worker'] is worker,'Actual controller child/root identity route')
    check(worker.operation.workspace_bound()['total_bytes']<=512*2**20,'Source-derived full stockFP32 staging guard, actual allocator separately bounded')
    source=inspect.getsource(worker.old.old.run)
    for before,after in worker.edits:source=source.replace(before,after,1)
    check('torch.use_deterministic_algorithms(False,warn_only=False)' in source
        and 'torch.use_deterministic_algorithms(True,warn_only=False)' not in source,
        'OrdinaryFalse established before all operations; no strictTrue initial screen')
    check('cpu[\'mask\']' not in worker.after and 'operation.native_mask(torch,q.device)' in worker.after,
        'No recorded/historicalmask substituted for source-derived currentBOOL mask')
    calls=[]
    def forward(*args,**kwargs):calls.append(('FW',args,kwargs));return ('output','lse','seed','offset',32212,32212)
    def backward(*args,**kwargs):calls.append(('BW',args,kwargs));return ('dq','dk','dv','bias')
    fake=S(autograd=S(Function=object,function=S(once_differentiable=lambda f:f)),
        ops=S(aten=S(_efficient_attention_forward=forward,_efficient_attention_backward=backward)))
    for name,factory,split in (('None',worker.operation.base.create,None),('S1',worker.operation.create_S1,1)):
        attention=factory(fake,enabled=True)
        primitive=next(cell.cell_contents for cell in attention.__closure__ if isinstance(cell.cell_contents,type))
        ctx=S(needs_input_grad=(True,True,True));ctx.save_for_backward=lambda *args:setattr(ctx,'saved_tensors',args)
        calls.clear();check(primitive.forward(ctx,'q','k','v')=='output','Original windowFW output identity '+name)
        check(primitive.backward(ctx,'same_incoming')==('dq','dk','dv'),'Original complete firstorder gradients '+name)
        check(calls[0][1]==('q','k','v',None,None,None,None,None,0.,1,True)
            and calls[0][2]==dict(scale=1.,window_size=512),'Exact original causal/window512 FW args '+name)
        check(calls[1][1]==('same_incoming','q','k','v',None,'output',None,None,32212,32212,'lse',0.,'seed','offset',1,False)
            and calls[1][2]==dict(scale=1.,num_splits_key=split,window_size=512,shared_storage_dqdkdv=False),
            'Exact VJP save/incoming/layout contract; only split differs '+name)
    for q in (0,1,511,512,513,32211):
        for k in (0,max(0,q-512),max(0,q-511),q,q+1,32211):
            check(worker.operation.base.allowed(q,k)==(k<=q and k>q-512),'Source-matching scalar causal512 boundary')
    check(not any(name in sys.modules for name in ('torch','numpy','transformers','triton','safetensors','pynvml')),
        'No framework/GPU/authority/tensor payload imports or calls')
    return dict(schema='current32K_local_window_diagnostic_CPUproof_v1',passed=True,checks=checks,
        protected_mutations=mutations,seconds=time.monotonic()-began,CPU=43,framework_imports=0,GPU_calls=0,
        retained_payload_reads='Header432B only, no tensor values or full content hash',actual_AP_or_dispatch=False,
        scalar_actual_factory_and_metadata_paths=True,CUDA_ABI_or_tensor_math_checked=False,
        actual_native_MASK_values_or_dispatch_checked=False,numerical_or_quality_qualified=False,
        source_sha256=builder.sources())


if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_proof'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),mutations=proof['protected_mutations'],
        seconds=proof['seconds'],PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF))))
