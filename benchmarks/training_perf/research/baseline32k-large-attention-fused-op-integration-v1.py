"""Current whole global FW/VJP on one retained1924-token numerical cohort."""
import ast
import importlib.util
from pathlib import Path
from types import ModuleType,SimpleNamespace

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-attention-fused-op-'


def load(suffix,name):
    spec=importlib.util.spec_from_file_location(name,HERE/(PREFIX+suffix))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


runner=load('runner-v1.py','frozen_whole_attention_runner')
numeric=load('numerical-worker-v2.py','frozen_operation_guards')
candidate=runner.candidate()
POLICY=dict(runner.POLICY,exact_zero_reference_row_failures_max=0,
    scope='Same historical diagnostic bounds plus explicit exact-zero-row gate; no qualified full-model tolerance')
LIMITS=dict(runner.LIMITS,root_queue_timeout_seconds=120,worker_timeout_seconds=90,
    GPU_peak_reserved_bytes=4*2**30,fixture_CUDA_bytes_max=2**30)


def sources(fused):
    core,pointwise,provider=(candidate.sources() if fused else candidate.native().sources())
    lengths=candidate.native().LENGTHS
    changes=[(f'q.shape[2] not in {lengths!r}',f'q.shape[2] not in {(1924,*lengths)!r}'),
        (f'total not in {lengths!r}',f'total not in {(1924,*lengths)!r}')]
    original=core,pointwise
    core=change(core,changes[0])
    pointwise=change(pointwise,changes[1])
    if (core.replace(changes[0][1],changes[0][0],1),pointwise.replace(changes[1][1],changes[1][0],1))!=original:
        raise ValueError('Only held historical1924 geometry admission; arithmetic unchanged')
    ast.parse(core);ast.parse(pointwise)
    return core,pointwise,provider


def change(source,seam):
    before,after=seam
    if source.count(before)!=1 or after in source:raise ValueError('One original length predicate')
    return source.replace(before,after,1)


def backend(torch,fused):
    core,pointwise,provider=sources(fused)
    namespace={};exec(compile(pointwise,__file__+':geometry','exec'),namespace)
    module=ModuleType('historical1924_current_fused' if fused else 'historical1924_current_native')
    module.__dict__['_fused_pack']=namespace['_pointwise'](torch,provider._bind_kernel())
    if fused:module.__dict__['_fused_kv']=candidate.contraction(torch,candidate.bind_kernel())
    exec(compile(core,__file__+':current_math','exec'),module.__dict__)
    return provider._load('fill').create(torch,module.create(torch,enabled=True),enabled=True)


def fixture_gate(receipt,length):
    numeric.require(receipt['cohort']=='historical1924_global_numerical_only' and length==1924
        and receipt['metadata']['kind']=='global' and receipt['metadata']['mask_length']==1924
        and receipt['metadata']['window'] is None and receipt['metadata']['scaling']==1.0
        and receipt['metadata']['groups']==8 and receipt['metadata']['completed'] is True,
        'Actual unchanged historical global represented BF16 cohort; no32K timing claim')


def retained_reference(torch,q,k,v,incoming,reference_tensors):
    shapes=dict(Y=tuple(incoming.shape),gQ=tuple(q.shape),gK=tuple(k.shape),gV=tuple(v.shape))
    numeric.require(set(reference_tensors)==set(shapes),'Complete retained FP32 reference')
    for name,value in reference_tensors.items():
        numeric.require(value.dtype==torch.float32 and tuple(value.shape)==shapes[name]
            and bool(torch.isfinite(value).all().item()),'Actual finite same-shape FP32 oracle: '+name)
    return {name:value.to(q.device,non_blocking=False) for name,value in reference_tensors.items()}


def errors(torch,observed,reference):
    row=runner.errors(torch,observed,reference)
    actual=observed.reshape(-1,512);ref=reference.reshape(-1,512)
    zeros=failures=0
    for start in range(0,ref.shape[0],128):
        zero=(ref[start:start+128]==0).all(-1)
        zeros+=int(zero.sum().item())
        failures+=int((zero&(actual[start:start+128]!=0).any(-1)).sum().item())
    row.update(exact_zero_reference_rows=zeros,exact_zero_reference_row_failures=failures,
        diagnostic_screen_pass=row['diagnostic_screen_pass'] and failures==0)
    return row


contract=SimpleNamespace(native=lambda:SimpleNamespace(create=lambda torch,enabled=False:backend(torch,False)),
    create=lambda torch,enabled=False:backend(torch,True))
edits=[('fixture_receipt, enabled=False, counter_evidence=None',
        'fixture_receipt, reference_tensors, enabled=False, counter_evidence=None'),
    ('ideal = timed("FP32_reference_FW_and_VJP", lambda: reference().reference(torch,q,k,v,incoming,None,1.0))',
     'ideal = timed("retained_FP32_reference_CUDA_copy", lambda: retained_reference(torch,q,k,v,incoming,reference_tensors))'),
    ('    unchanged = comparisons["Y"]',
     '    first = {scope:next((dict(component=name,metrics=comparisons[name][scope]) for name in ("Y","gQ","gK","gV") if not comparisons[name][scope]["diagnostic_screen_pass"]),None) for scope in ("native_to_FP32","candidate_to_FP32")}\n    first_gradient = {scope:next((dict(component=name,metrics=comparisons[name][scope]) for name in ("gQ","gK","gV") if not comparisons[name][scope]["diagnostic_screen_pass"]),None) for scope in ("native_to_FP32","candidate_to_FP32")}\n    unchanged = comparisons["Y"]'),
    ('fixture_receipt=fixture_receipt, policy=POLICY',
     'fixture_receipt=fixture_receipt, first_local_failure=first,first_gradient_failure=first_gradient,policy=POLICY'),
    ('Matched single global attention FW/VJP only. JIT separated. No 600s, whole-job, model-quality or attention-fraction claim.',
     'Historical1924 numerical integration only. Current native/fused whole FW/VJP, retained same-input FP32. JIT separated; no32K performance,600s,wholejob or model-quality claim.')]
run=numeric.private(runner.run,edits,dict(candidate=lambda:contract,fixture_gate=fixture_gate,
    retained_reference=retained_reference,errors=errors,POLICY=POLICY,LIMITS=LIMITS,__file__=__file__))

if __name__=='__main__':
    print('{"default_off":true,"GPU_calls":0,"framework_imports":0,"historical1924_numerical_cohort":true}')
