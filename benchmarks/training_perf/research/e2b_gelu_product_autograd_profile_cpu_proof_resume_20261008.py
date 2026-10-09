"""Tiny stdlib API/identity-hook/raw-trace contract proof; no real frameworks."""
import ast
from contextlib import nullcontext
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace
import e2b_gelu_product_autograd_profile_resume_20261008 as worker
import e2b_gelu_product_autograd_profile_readout_resume_20261008 as reader


def main():
    began=time.monotonic();os.sched_setaffinity(0,{36,37});checks=[];calls=[]
    def check(name,value):
        if not value:raise AssertionError(name)
        checks.append(name)
    def reject(name,callback):
        try:callback()
        except ValueError:check(name,True)
        else:raise AssertionError(name)
    class Tensor:
        def __init__(self,name):self.name=name;self.grad=None;self.shape=(1,3,6144);self.dtype='BF16';self.requires_grad=False
        def detach(self):calls.append(('detach',self.name));return Tensor(self.name+'.leaf')
        def requires_grad_(self,value):self.requires_grad=value;return self
        def __mul__(self,other):calls.append(('mul',self.name,other.name));return Tensor('Z')
        def stride(self):return (18432,6144,1)
        def numel(self):return 18432
        def element_size(self):return 2
    def gelu(g,approximate):calls.append(('gelu',g.name,approximate));return Tensor('A')
    def grad(z,leaves,incoming,retain_graph,create_graph):
        calls.append(('grad',z.name,[t.name for t in leaves],incoming.name,retain_graph,create_graph))
        return Tensor('gG'),Tensor('gU')
    tensor=Tensor('saved');hooks=[]
    class Hook:
        def __init__(self,pack,unpack):self.pack=pack;self.unpack=unpack
        def __enter__(self):
            hooks.append(self);check('pack_identity',self.pack(tensor) is tensor)
            check('unpack_identity',self.unpack(tensor) is tensor)
        def __exit__(self,*args):pass
    torch=SimpleNamespace(nn=SimpleNamespace(functional=SimpleNamespace(gelu=gelu)),
        autograd=SimpleNamespace(grad=grad,graph=SimpleNamespace(saved_tensors_hooks=Hook)),
        profiler=SimpleNamespace(record_function=lambda _:nullcontext()))
    candidate=SimpleNamespace(product=lambda g,u:(calls.append(('candidate',g.name,u.name)) or Tensor('Z')))
    operands=tuple(Tensor(n) for n in ('G','U','gZ'))
    for arm in ('native','candidate'):
        calls.clear();out=worker.api_call(torch,candidate,*operands,arm,scoped=True)
        check(arm+'_fresh_leaf_same_storage_no_clone',calls[:2]==[('detach','G'),('detach','U')])
        check(arm+'_original_incoming_no_create_or_retain',calls[-1]==('grad','Z',['G.leaf','U.leaf'],'gZ',False,False))
        check(arm+'_three_outputs',tuple(t.name for t in out)==('Z','gG','gU'))
        if arm=='native':check('original_gelu_tanh_then_product',calls[2:4]==[('gelu','G.leaf','tanh'),('mul','A','U.leaf')])
        else:check('qualified_custom_product_only',calls[2]==('candidate','G.leaf','U.leaf'))
        _,obs=worker.saved_observation(torch,candidate,operands,arm)
        check(arm+'_metadata_observer_untimed_identity',obs['pack_calls']==obs['unpack_calls']==1
            and obs['inside_profile'] is False and obs['pack_metadata'][0]['logical_bytes']==36864)
    reject('unknown_arm_rejected',lambda:worker.api_call(torch,candidate,*operands,'bad'))
    reject('default_off_preflight_rejected_before_framework',lambda:worker.preflight(
        {'schema':'e2b_gelu_product_autograd_profile_plan_v1','dispatch_admitted':False,'default_off':True}))
    blocks=[];events=[]
    for c in range(2):
        for i,arm in enumerate(('native','candidate','candidate','native')):
            label=f'GELU/BLOCK/captured_narrow/{c}/{i}/{arm}';idx=4*c+i;start=1000*idx
            blocks.append({'label':label})
            events.extend([{'ph':'X','name':label,'cat':'user_annotation','pid':1,'tid':2,'ts':start,'dur':100},
                {'ph':'X','name':'aten::mul','cat':'cpu_op','pid':1,'tid':2,'ts':start+2,'dur':3},
                {'ph':'X','name':'cudaLaunchKernel','cat':'cuda_runtime','pid':1,'tid':2,'ts':start+8,'dur':4,
                 'args':{'correlation':idx}},
                {'ph':'X','name':'testkernel','cat':'kernel','pid':0,'tid':7,'ts':start+20,'dur':50,
                 'args':{'correlation':idx}}])
    result=reader.assess_trace(iter(events),blocks)
    check('unique_same_thread_launch_kernel_join_full_coverage',result['source_attribution_gate_pass'] is True
        and result['unique_block_kernel_duration_coverage']==1 and len(result['blocks'])==8)
    check('kernel_and_CPU_counts_not_conflated',all(v['CUDA_launch_calls']==1 and v['kernel_names']['testkernel']['calls']==1
        and v['CPU_ops']['aten::mul']['calls']==1 for v in result['blocks'].values()))
    ambiguous=copy.deepcopy(events);ambiguous.append(copy.deepcopy(events[2]))
    out=reader.assess_trace(iter(ambiguous),blocks)
    check('duplicate_correlation_stays_unknown',out['source_attribution_gate_pass'] is False
        and out['unassigned_kernel_sum_us']==50 and len(out['unassigned_kernels'])==1)
    foreign=copy.deepcopy(events);foreign[2]['tid']=99
    check('foreign_thread_not_joined',reader.assess_trace(iter(foreign),blocks)['source_attribution_gate_pass'] is False)
    duplicate=copy.deepcopy(events);duplicate.append(copy.deepcopy(events[0]))
    reject('duplicate_block_rejected',lambda:reader.assess_trace(iter(duplicate),blocks))
    invalid=copy.deepcopy(events);invalid[0]['dur']=float('nan')
    reject('nonfinite_duration_rejected',lambda:reader.assess_trace(iter(invalid),blocks))
    reject('missing_actual_binding_rejected',lambda:reader.admit({'operation':None}))
    source=Path(worker.__file__).read_text();tree=ast.parse(source)
    check('no_top_level_framework_import',not any(isinstance(n,ast.Import) and any(a.name in ('torch','triton','safetensors')
        for a in n.names) for n in tree.body))
    check('no_expensive_profiler_decode',all(s not in source for s in ('prof.events(','key_averages(','export_stacks(')))
    check('profiler_fresh_leaves_forward_plus_grad_and_release','values=api_call' in source and 'del values' in source
        and 'saved_hooks_inside_profile' in source and 'with_stack=False' in source)
    for file in (Path(worker.__file__),Path(reader.__file__)):
        completed=subprocess.run([sys.executable,str(file)],capture_output=True,text=True,check=True)
        d=json.loads(completed.stdout);check(file.stem+'_defaultoff_zero',d['dispatch_admitted'] is False
            and d['GPU_calls']==d['framework_imports']==d['payload_reads']==0)
        compile(file.read_text(),str(file),'exec')
    check('no_framework_modules_after_proof',not any(n in sys.modules for n in ('torch','triton','numpy','safetensors')))
    result={'schema':'e2b_gelu_product_autograd_profile_CPU_proof_v1','status':'PASS','checks':checks,
        'check_count':len(checks),'source_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (Path(worker.__file__),Path(reader.__file__),Path(__file__).resolve())},
        'CPU':{'wall_seconds':time.monotonic()-began,'peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            'affinity':sorted(os.sched_getaffinity(0))},'actual_new_outputs_or_traces_read':False,'framework_imports':0,
        'GPU_calls':0,'scope':'Fake API/identity hooks/raw correlation joins, source/defaultoff guards. No actual GPU performance or full synthetic queue admission.'}
    output=Path(__file__).parent/'e2b-gelu-product-autograd-profile-resume-20261008-CPU-proof-v1.json'
    with output.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps({'status':'PASS','checks':len(checks),'seconds':result['CPU']['wall_seconds']}))


if __name__=='__main__':main()
