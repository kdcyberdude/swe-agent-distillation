"""Bounded actual-class CPU proof for the passive MLP multiply capture."""
import ast
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
ENTRY=HERE/'e2b_mlp_mul_capture_resume_20261008.py'
PLAN=HERE/'e2b-mlp-mul-capture-resume-20261008-preparation-v1.json'
OUTPUT=HERE/'e2b-mlp-mul-capture-resume-20261008-CPU-proof-v1.json'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    started=time.monotonic();checks=[]
    def check(value,name):
        if not value:raise AssertionError(name)
        checks.append(name)
    def rejects(call,name):
        try:call()
        except ValueError:checks.append(name);return
        raise AssertionError(name+' did not reject')
    plan=json.loads(PLAN.read_text())
    with tempfile.TemporaryDirectory() as temporary:
        target=Path(temporary)/'unused'
        common=[sys.executable,str(ENTRY),'--plan',str(PLAN),'--output',str(target)]
        prepared=subprocess.run(common,capture_output=True,text=True,check=True)
        check(json.loads(prepared.stdout)['Torch_imports']==0 and not target.exists(),'default-off has zero Torch/GPU/output')
        held=subprocess.run([*common,'--run'],capture_output=True,text=True)
        check(held.returncode!=0 and 'requires root admission' in held.stderr and not target.exists(),'held run rejects before framework/output')
    spec=importlib.util.spec_from_file_location('_mlp_mul_capture_cpu',ENTRY)
    entry=importlib.util.module_from_spec(spec);spec.loader.exec_module(entry)
    source=Path(plan['sft_worker']).read_text();fork=entry.fork_source(source,plan['observer_patch'])
    tree=ast.parse(fork)
    removed=0
    for node in ast.walk(tree):
        for field,value in ast.iter_fields(node):
            if isinstance(value,list):
                replacement=[]
                for child in value:
                    if isinstance(child,ast.Expr) and isinstance(child.value,ast.Call) and isinstance(child.value.func,ast.Name) and child.value.func.id=='_e2b_mlp_mul_capture_begin':
                        removed+=1
                    else:replacement.append(child)
                setattr(node,field,replacement)
    check(removed==1 and ast.dump(tree,include_attributes=False)==ast.dump(ast.parse(source),include_attributes=False),'original SFT AST exact after one observer statement deletion')
    check(hashlib.sha256(fork.encode()).hexdigest()==plan['executed_source_fork_sha256'],'executed source fork pin')
    rejects(lambda:entry.fork_source('absent',plan['observer_patch']),'missing source seam')
    rejects(lambda:entry.fork_source(source+plan['observer_patch']['old'],plan['observer_patch']),'duplicate source seam')
    import torch
    from torch.utils.checkpoint import checkpoint,create_selective_checkpoint_contexts,CheckpointPolicy
    from transformers.models.gemma4.modeling_gemma4 import Gemma4TextMLP,Gemma4RMSNorm
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.manual_seed(814)
    check(not torch.cuda.is_initialized(),'zero CUDA initialization')
    config=SimpleNamespace(num_hidden_layers=35,num_kv_shared_layers=20,use_double_wide_mlp=True,
        hidden_size=16,intermediate_size=32,hidden_activation='gelu_pytorch_tanh')
    baseline=Gemma4TextMLP(config,0).to(dtype=torch.bfloat16)
    for parameter in baseline.parameters():parameter.requires_grad_(False)
    x0=torch.randn(1,5,16,dtype=torch.bfloat16)
    incoming=torch.randn(1,5,16,dtype=torch.bfloat16)
    original_mlp,original_norm=Gemma4TextMLP.forward,Gemma4RMSNorm.forward
    module_spec={'module':'tiny_original_class.mlp','shape':[1,5,32]}
    cases=[]
    def raw(value):return value.detach().contiguous().view(torch.uint8).numpy().tobytes()
    def forward(module,x,mode):
        if mode=='eager':return module(x)
        if mode=='checkpoint':return checkpoint(module,x,use_reentrant=False)
        def policy(context,operation,*args,**kwargs):
            return CheckpointPolicy.MUST_SAVE if operation==torch.ops.aten.mm.default else CheckpointPolicy.PREFER_RECOMPUTE
        return checkpoint(module,x,use_reentrant=False,context_fn=lambda:create_selective_checkpoint_contexts(policy))
    for mode in ('eager','checkpoint','selective_mm_checkpoint'):
        native=copy.deepcopy(baseline);observed=copy.deepcopy(baseline)
        nx=x0.clone().requires_grad_(True);ox=x0.clone().requires_grad_(True)
        ny=forward(native,nx,mode);ng=torch.autograd.grad(ny,nx,incoming)[0]
        capture=entry.Capture(torch,observed,module_spec,torch.device('cpu'))
        try:
            oy=forward(observed,ox,mode);og=torch.autograd.grad(oy,ox,incoming)[0]
            record=capture.finish();t=capture.tensors
            check(raw(ny)==raw(oy) and raw(ng)==raw(og),mode+' forward and full original input gradient byte exact')
            check(raw(t['Z'])==raw(t['A']*t['U']),mode+' original product byte exact')
            check(raw(t['gA'])==raw(t['gZ']*t['U']) and raw(t['gU'])==raw(t['gZ']*t['A']),mode+' original both multiply partial gradients byte exact')
            check(all(p.grad is None and not p.requires_grad for p in observed.parameters()),mode+' frozen original weights untouched')
            check(record['gradient_observations']=={'gZ':1,'gA':1,'gU':1},mode+' initial tensor gradient hooks observed exactly once')
            check(len(t)==7 and all(v.dtype==torch.bfloat16 and list(v.shape)==[1,5,32] for v in t.values()),mode+' seven actual BF16 arrays')
            cases.append({'mode':mode,'record':record,'output_sha256':hashlib.sha256(raw(oy)).hexdigest(),
                'input_gradient_sha256':hashlib.sha256(raw(og)).hexdigest(),
                'fixture_sha256':{name:hashlib.sha256(raw(value)).hexdigest() for name,value in t.items()}})
        finally:capture.close()
        check(not capture.handles and not observed.act_fn._forward_hooks and not observed.up_proj._forward_hooks
            and not observed.down_proj._forward_pre_hooks,mode+' all observers removed')
    module=copy.deepcopy(baseline);capture=entry.Capture(torch,module,module_spec,torch.device('cpu'))
    try:
        rejects(capture.finish,'missing native gradients')
        rejects(lambda:capture.retain('bad',torch.zeros(1,5,32,dtype=torch.float32)),'wrong represented dtype')
        rejects(lambda:capture.retain('bad',torch.zeros(1,4,32,dtype=torch.bfloat16)),'wrong geometry')
        x=x0.clone().requires_grad_(True)
        a=module.act_fn(module.gate_proj(x));u=module.up_proj(x)
        rejects(lambda:module.down_proj((a*u)*2),'scaled/nonoriginal product producer')
    finally:capture.close()
    module=copy.deepcopy(baseline);capture=entry.Capture(torch,module,module_spec,torch.device('cpu'))
    try:
        g=torch.ones(1,5,32,dtype=torch.bfloat16);hook=capture.hook('gZ')
        check(hook(g) is None and raw(g)==raw(torch.ones_like(g)),'gradient observer returns None and retains copy')
        g.zero_();check(bool((capture.tensors['gZ']==1).all()),'retained CPU copy has no original alias')
        rejects(lambda:hook(g),'repeated ambiguous gradient')
    finally:capture.close()
    check(Gemma4TextMLP.forward is original_mlp and Gemma4RMSNorm.forward is original_norm,'original MLP and norm methods unchanged')
    check(not torch.cuda.is_initialized(),'final zero CUDA initialization')
    elapsed=time.monotonic()-started
    result={'schema':'e2b_native_mlp_mul_capture_cpu_proof_v1','status':'PASS','checks':checks,
        'check_count':len(checks),'cases':cases,'entry_sha256':digest(ENTRY),'preparation_sha256':digest(PLAN),
        'proof_source_sha256':digest(__file__),'wall_seconds':elapsed,
        'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        'CPU_affinity':sorted(os.sched_getaffinity(0)),'Torch_threads':torch.get_num_threads(),
        'CUDA_initialized':torch.cuda.is_initialized(),'models_or_retained_training_fixtures_loaded':False,
        'scope':'Actual installed original Gemma4TextMLP class, tiny BF16 CPU tensors/frozen weights; CPU wiring and unchanged checkpoint semantics only. No GPU arithmetic, real model, timing or training qualification.'}
    check(elapsed<110 and result['peak_RSS_bytes']<2*1024**3,'bounded CPU resource receipt')
    result['check_count']=len(checks)
    with OUTPUT.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':elapsed,'RSS':result['peak_RSS_bytes']}))


if __name__=='__main__':main()
