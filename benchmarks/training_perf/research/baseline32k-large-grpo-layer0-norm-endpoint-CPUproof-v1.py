"""Actual retained codec/source endpoints and original controller prefix, CPU only."""
import ast
import copy
from datetime import datetime,timezone
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import FunctionType,ModuleType,SimpleNamespace

worker=__import__('baseline32k-large-grpo-layer0-norm-endpoint-worker-v1')
controller=__import__('baseline32k-large-grpo-layer0-norm-endpoint-controller-v1')
root=__import__('baseline32k-large-grpo-layer0-norm-endpoint-root-v1')
builder=__import__('baseline32k-large-grpo-layer0-norm-endpoint-PREP-build-v1')
def main():
    worker.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45/no GPU proof')
    began=time.monotonic();checks=[];mutations=[]
    def check(value,name):worker.require(value,name);checks.append(name)
    plan=builder.build(include_proof=False)
    admitted=dict(plan,default_off=False,dispatch_allowed=True,
        root_admission=dict(review={},attempt_id='0'*32,admitted=True))
    check(worker.validate_plan(plan,admitted) is admitted,'Actual exact retained fixture/policy/resource guards')
    for key in plan:
        bad=copy.deepcopy(admitted);bad[key]='__mutated__'
        try:worker.validate_plan(plan,bad)
        except (ValueError,TypeError,KeyError):mutations.append(key)
        else:raise ValueError('Protected plan mutation accepted: '+key)
    check(controller.main.sft600_source_inverse_verified,'Complete original collector source inverse outside GPU1/completion fields')
    check(controller.main.__globals__['WORKER']==worker.ENTRY
        and controller.main.__globals__['worker'] is worker
        and controller.main.__globals__['root_identity'].__globals__['worker'] is worker,'Actual controller current worker/source routes')
    tree=ast.parse(inspect.getsource(worker.operation.run));calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
    check(sum(isinstance(n.func,ast.Attribute) and n.func.attr=='rms_norm' for n in calls)==1,
        'Exactly one original C RMS endpoint in actual operation source')
    check(not any(isinstance(n.func,ast.Attribute) and n.func.attr in ('backward','step','matmul') for n in calls),
        'No backward/optimizer/matrix/model operation')
    import torch
    x,w=worker.operation.codec(torch,worker.read(builder.FIXTURE))
    check(x.shape==(1,5376) and w.shape==(5376,) and x.dtype==w.dtype==torch.bfloat16,'Actual represented BF16 row/directscale codec')
    original=worker.read(worker.HERE/'baseline32k-large-grpo-layer0-norm-CPUreference-v1.json')
    with torch.no_grad():
        reference64,reference32=worker.operation.references(torch,x,w)
        hf=worker.operation.extract(worker.operation.HF,'Gemma4RMSNorm',dict(torch=torch,nn=torch.nn))(5376,eps=1e-6).to(dtype=torch.bfloat16)
        hf.weight.data.copy_(w)
        native=worker.operation.extract(worker.operation.IR,'rms_norm',dict(torch=torch,Tensor=object))
        values=dict(stock_HF=hf(x),native_IR_proxy=native(x,w,1e-6))
        for name,value in values.items():
            raw=value.contiguous().view(torch.uint8).numpy().tobytes()
            expected=original['source_HF_output_BF16_sha256' if name=='stock_HF' else 'source_native_IR_output_BF16_sha256']
            check(hashlib.sha256(raw).hexdigest()==expected,'Actual source endpoint reproduces tiny original CPU receipt '+name)
            result=worker.operation.summary(torch,value,reference64,worker.operation.POLICY['relative_tolerances'][name])
            check(result['finite'] and result['outliers']==0,'Declared rounding-bound CPU reference screen '+name)
    check(reference64.device.type=='cpu' and reference32.dtype==torch.float32,'FP64 operation reference exclusively CPU; FP32oracle distinct')
    try:worker.operation.references(torch,SimpleNamespace(device=SimpleNamespace(type='cuda')),w)
    except ValueError:checks.append('GPU reference input rejected before FP64 operation')
    else:raise ValueError('GPU FP64 reference accepted')
    class Boundary(Exception):pass
    admissions=[];leases=[];base=ModuleType('pm_sft_pcie_controller_v1');base.LAB=worker.ROOT/'grpo_workstation_lab'
    def inherited(*args):leases.append(args);raise Boundary()
    base.inherited_leases=inherited;previous=sys.modules.get(base.__name__);argv=sys.argv;sys.modules[base.__name__]=base
    try:
        with tempfile.TemporaryDirectory(prefix='norm-endpoint-CPU-prefix-') as temp:
            def held(path):admissions.append(path);return admitted
            fake=SimpleNamespace(AP=worker.AP,admission=held,require=worker.require)
            function=FunctionType(controller.main.__code__,dict(controller.main.__globals__,worker=fake),'actual_prefix')
            sys.argv=[str(worker.HERE/(worker.PREFIX+'controller-v1.py')),'--run','--output',str(Path(temp)/'output')]
            try:function()
            except Boundary:pass
            else:raise ValueError('Actual controller did not stop at lease boundary')
        check(admissions==[worker.AP] and leases==[(base.LAB,plan['GPU_UUIDs'])],'Actual controller AP route through seven-FD boundary, no fake lease/authority')
    finally:
        sys.argv=argv
        if previous is None:sys.modules.pop(base.__name__,None)
        else:sys.modules[base.__name__]=previous
    sys.path.insert(0,str(worker.HERE.parent))
    from gpu_queue import validate
    check(validate(root.manifest(plan,plan['source_sha256']),verify_sources=False)['gpus']==list(range(6)),
        'Actual held queue schema/resources/source path validates; no admission/queue')
    for name in ('operation','worker','controller','root'):
        path=worker.HERE/(worker.PREFIX+name+'-v1.py')
        result=subprocess.run([sys.executable,'-B',str(path)],env=dict(os.environ,CUDA_VISIBLE_DEVICES=''),capture_output=True,text=True,timeout=10)
        check(result.returncode==0 and json.loads(result.stdout)['default_off'] is True,'Actual default-off '+name)
    check(not torch.cuda.is_initialized(),'CUDA remains uninitialized')
    files=[worker.HERE/(worker.PREFIX+name+'-v1.py') for name in builder.SOURCE_NAMES]
    proof=dict(passed=True,checked_at_UTC=datetime.now(timezone.utc).isoformat(),CPU_affinity=[45],seconds=time.monotonic()-began,
        checks=checks,protected_mutations=mutations,GPU_calls=0,CUDA_initialized=False,authority_calls=0,model_bytes_read=0,
        original_C_GPU_endpoint_executed=False,native_compiled_body_measured=False,numerical_qualified=False,
        source_sha256={str(path):worker.sha(path) for path in files},peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    check(proof['peak_RSS_bytes']<=2*2**30,'CPU proof≤2GiB')
    path=worker.HERE/(worker.PREFIX+'CPUproof-v1.json');worker.write(path,proof);worker.write(worker.PREP,builder.build())
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=len(mutations),seconds=proof['seconds'],PREP_sha256=worker.sha(worker.PREP))))
if __name__=='__main__':main()
