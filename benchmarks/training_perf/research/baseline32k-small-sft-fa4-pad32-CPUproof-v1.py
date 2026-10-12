"""Pure CPU source/metadata proof of candidate-only padding, hooks and routes."""
import copy
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time
from types import SimpleNamespace,FunctionType
worker=__import__('baseline32k-small-sft-fa4-pad32-worker-v1')
controller=__import__('baseline32k-small-sft-fa4-pad32-controller-v1')
builder=__import__('baseline32k-small-sft-fa4-pad32-PREP-build-v1')


def prove():
    if os.sched_getaffinity(0)!={45} or os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise ValueError('CPU45/no CUDA')
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));resource.setrlimit(resource.RLIMIT_CPU,(30,30))
    began=time.monotonic();checks=[]
    def check(value,label):
        if not value:raise AssertionError(label)
        checks.append(label)
    prep=builder.build();plan=dict(prep,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(prep,plan) is plan,'Actual held/admitted validation retains original FA4 resources/inputs and exact padding')
    for key in plan['padding']:
        bad=copy.deepcopy(plan);bad['padding'][key]='MUTATED'
        try:worker.validate_plan(prep,bad)
        except ValueError:pass
        else:raise AssertionError('Protected padding mutation accepted')
    check(worker.run.__code__ is worker.base.run.__code__ and controller.main.__code__ is controller.base.main.__code__,
        'Original FA4 numerical worker/controller bodies unchanged; only namespace routing and padding operation differ')
    check(worker.main.__globals__['run'] is worker.run and controller.main.__globals__['WORKER']==worker.ENTRY,
        'Actual new public main/child routes exact owned worker')
    for name in ('admission','queue_sources','identity_gate'):
        check(all(getattr(worker,name).__globals__[key]==getattr(worker,key) for key in ('AP','PREP','ENTRY')),
            'Actual original source/lease route '+name)
    class Boundary(Exception):pass
    old_admission,old_argv=worker.admission,sys.argv;called=[]
    try:
        worker.admission=lambda p:called.append(p) or (_ for _ in ()).throw(Boundary())
        sys.argv=[str(Path(controller.__file__).resolve()),'--run','--output','/CPU-only-unpublished']
        try:controller.main()
        except Boundary:pass
        else:raise AssertionError('Actual controller did not reach AP boundary')
    finally:worker.admission=old_admission;sys.argv=old_argv
    check(called==[worker.AP],'Actual public argparse reaches only the new AP boundary; no authority issued')

    # Metadata stands in for tensor storage: production padding/hooks execute,
    # original math and actual tensor/FP32/CuTe correctness are not simulated.
    class Tensor:
        def __init__(self,shape,source=None,zero=False,nonzero=0):
            self.shape=tuple(shape);self.source=source;self.zero=zero;self.nonzero=nonzero
            self.dtype='BF16';self.device='CPU-metadata';self.is_cuda=True;self.hook=None
        def register_hook(self,fn):self.hook=fn
        def __getitem__(self,key):
            if self.hook is not None:
                gradient=Tensor(self.shape)
                check(self.hook(gradient) is gradient,'Passive actual padded incoming hook preserves gradient identity')
            shape=list(self.shape)
            for axis,item in enumerate(key):
                if isinstance(item,slice):shape[axis]=len(range(*item.indices(shape[axis])))
            return Tensor(shape,self,self.zero,self.nonzero)
    class Scalar:
        def __init__(self,value):self.value=value
        def all(self):return self
        def item(self):return self.value
    cats=[];calls=[]
    def cat(values,dim):
        shape=list(values[0].shape);shape[dim]+=values[1].shape[dim]
        check(values[1].zero and values[1].shape[dim]==12 and dim==1,'Only12future candidate BTHD zero rows appended')
        value=Tensor(shape,tuple(values));cats.append(value);return value
    torch=SimpleNamespace(cat=cat,zeros=lambda shape,**kw:Tensor(shape,zero=True),
        isfinite=lambda t:Scalar(True),count_nonzero=lambda t:Scalar(t.nonzero))
    operation=worker.operation;original_configure=operation.base.configure
    def stub_original(binding,deadline,*,enabled=False):
        def run(torch,q,k,v,incoming,mask,*,enabled=False):
            check(q is source_q and k is source_k and v is source_v and incoming is source_incoming,
                'Original native/FP32 run receives identical represented operands and incoming objects')
            for _ in range(2):
                answer=binding.flash_attn_func(q,k,v,**operation.PARAMETERS)
                check(answer[0].shape==(1,32212,8,256),'Padded candidate output trimmed to exact original prefix')
            return dict(status='metadata_only',actual_tokens=32212,comparisons_to_FP32='not_executed')
        return SimpleNamespace(run=run)
    source_q=Tensor((1,32212,8,256));source_k=Tensor((1,32212,1,256));source_v=Tensor((1,32212,1,256));source_incoming=object()
    poison=[False]
    def kernel(*tensors,**parameters):
        check(parameters==operation.PARAMETERS,'Exact pinned scale1/causal511-0/softcap0/GQA public parameters unchanged')
        check([x.shape for x in tensors]==[(1,32224,8,256),(1,32224,1,256),(1,32224,1,256)],'Actual candidate passes fullpadded QKV geometry')
        for tensor,source in zip(tensors,(source_q,source_k,source_v)):
            check(tensor.source[0] is source and tensor.source[1].zero,'Every original operand object preserved before future padding')
            gradient=Tensor(tensor.shape,nonzero=1 if poison[0] else 0)
            check(tensor.hook(gradient) is gradient,'Passive fullpadded gradient hook returns original gradient identity')
        calls.append(parameters)
        return Tensor((1,32224,8,256)),None
    binding=SimpleNamespace(flash_attn_func=kernel)
    try:
        operation.base.configure=stub_original
        configured=operation.configure(binding,time.monotonic()+100,enabled=True)
        actual=configured.run(torch,source_q,source_k,source_v,source_incoming,None,enabled=True)
        check(actual['padding']['all_new_gradient_rows_exact_zero'] and len(actual['padding']['tail_gradient_evidence'])==2,
            'Production terminal zero gate accepts two complete3hook observations; useful padding count remains zero')
        check(actual['padding']['padding_counted_as_useful_work'] is False,'Synthetic rows are never useful FLOPs')
        with tempfile.TemporaryDirectory(prefix='fa4-pad32-proof-') as directory:
            poison[0]=True
            failed=operation.configure(binding,time.monotonic()+100,output=Path(directory),enabled=True)
            try:failed.run(torch,source_q,source_k,source_v,source_incoming,None,enabled=True)
            except ValueError:pass
            else:raise AssertionError('Nonzero future gradient accepted')
            evidence=json.loads((Path(directory)/'pad32.zero-gate-failure.json').read_text())
            check(evidence['padding']['all_new_gradient_rows_exact_zero'] is False and evidence['comparisons_to_FP32']=='not_executed',
                'Production failure evidence is durable before unchanged zero-row assertion; temporary fixture cleaned')
    finally:operation.base.configure=original_configure
    try:operation.configure(None,0)
    except ValueError:check(True,'Actual default-off operation rejects before framework/body')
    else:raise AssertionError('Default-off failed')
    for q in (0,511,32164,32192,32207,32211):
        for k in (0,max(0,q-512),max(0,q-511),q,32212,32223):
            check((k<32212 and k<=q and k>q-512)==(k<32224 and k<=q and k>q-512),
                'All original causal512 boundary decisions preserved; added future keys excluded')
    check(not any(name in sys.modules for name in ('torch','cutlass','flash_attn','triton','numpy','transformers','safetensors')),
        'No actual framework/package/tensors/payload/authority/GPU imports or reads')
    return dict(passed=True,checks=checks,seconds=time.monotonic()-began,CPU_affinity=sorted(os.sched_getaffinity(0)),
        framework_imports=0,GPU_calls=0,authority_calls=0,tensor_payload_reads=0,
        source_sha256=builder.sources(),actual_tensor_zero_gradients_or_numerics_verified=False,
        scope='Production new namespace/guard/CLI/padding/hooks/terminal publication paths tested with metadata stand-ins only. Original math inherited unchanged. Actual CuTe/FP32/tensor/backward behavior unknown until root dispatch.')


if __name__=='__main__':
    proof=prove();worker.write(builder.PROOF,proof);prep=builder.build()
    prep['source_proof'][str(builder.PROOF)]=worker.sha(builder.PROOF);worker.write(worker.PREP,prep)
    print(json.dumps(dict(passed=True,checks=len(proof['checks']),seconds=proof['seconds'],
        PREP_sha256=worker.sha(worker.PREP),proof_sha256=worker.sha(builder.PROOF),source_pins=len(prep['source_sha256']))))
