"""Default-off CPU outer-model/inlined-method compiler-origin regression only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
from types import ModuleType,MethodType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-compiler-ready-root-dispatch-prep-resume-20261011-'
CORE=H/'grpo31-original-M1-compiler-ready-recovery-resume-20261011-core-v1.py'
CORE_SHA='29a56676bc4c68d589e4ca36225e0b6867a9371238fbbf59ec174d69ce194c1e'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        if args.output:raise ValueError('Default-off no output')
        print('DEFAULT_OFF: root CPU46 permission; framework imports0');return
    expected=H/(P+'root-Dynamo-CPU-result-v2.json')
    assert args.output==expected and not expected.exists() and expected==expected.resolve()
    assert os.sched_getaffinity(0)=={46} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(45)
    raw=CORE.read_bytes();assert len(raw)<=32768 and hashlib.sha256(raw).hexdigest()==CORE_SHA
    core=ModuleType('_private_M1_CPU_namespace_source');core.__file__=str(CORE)
    exec(compile(raw,str(CORE),'exec'),core.__dict__)
    import torch  # Root only: in-memory CPU tensors, no vLLM/Marlin/model import.
    assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb';torch.set_num_threads(1)
    library=torch.library.Library('grpo31_M1_CPU_outer_origin_probe_v2','DEF')
    library.define('snapshot(Tensor x, Tensor y, Tensor(a!) saved_x, Tensor(b!) saved_y, Tensor(c!) valid) -> ()')
    def implementation(x,y,saved_x,saved_y,valid):
        saved_x.copy_(x);saved_y.copy_(y);valid.fill_(1)
    library.impl('snapshot',implementation,'CPU')
    torch.library.register_fake('grpo31_M1_CPU_outer_origin_probe_v2::snapshot')(lambda x,y,sx,sy,valid:None)
    x=torch.arange(8,dtype=torch.bfloat16,device='cpu').reshape(1,8)
    tensors=[torch.empty_like(x),torch.empty_like(x)];flags=[torch.zeros(1,dtype=torch.int32)]
    op=torch.ops.grpo31_M1_CPU_outer_origin_probe_v2.snapshot
    def snapshot(index,x,y):
        return op(x,y,*tensors[index*2:index*2+2],flags[index])
    assert set(snapshot.__code__.co_freevars)=={'op','tensors','flags'}
    native=ModuleType('_grpo31_M1_CPU_native_inner_v2');native.__file__=__file__;native.__dict__['torch']=torch
    sys.modules[native.__name__]=native
    source='def forward(self,x):\n    gate_up = torch.add(x,1)\n    return torch.mul(gate_up,2)\n'
    transformed=source.replace('    return torch.mul(gate_up,2)','    _m1_snapshot(0,x,gate_up)\n    return torch.mul(gate_up,2)')
    exec(compile(source,__file__+':native_inner','exec'),native.__dict__)
    native.NativeMLP=type('NativeMLP',(torch.nn.Module,),dict(__module__=native.__name__,forward=native.forward))
    class Outer(torch.nn.Module):
        def __init__(self,inner):super().__init__();self.inner=inner
        def forward(self,x):return self.inner(x)
    inner=native.NativeMLP();reference=inner(x)
    old_globals=dict(native.__dict__,_m1_snapshot=snapshot)
    exec(compile(transformed,__file__+':old_copied_inner','exec'),old_globals)
    inner.forward=MethodType(old_globals['forward'],inner)
    assert not hasattr(native,'_m1_snapshot') and inner.forward.__func__.__module__==native.__name__
    old_error=None
    try:torch.compile(Outer(inner),backend='eager',fullgraph=True)(x)
    except Exception as error:
        old_error=repr(error);assert '_m1_snapshot' in old_error and 'AttributeError' in old_error
    else:raise AssertionError('Outer inlining did not reproduce actual missing-module-attribute guard; no compiler PASS')
    torch._dynamo.reset()
    state={};namespace=core.compiler_namespace(native.forward,snapshot,state)
    exec(compile(transformed,__file__+':registered_private_inner','exec'),namespace)
    forward=namespace['forward'];inner.forward=MethodType(forward,inner)
    assert state['compiler_module'] is sys.modules[forward.__module__] and forward.__globals__ is vars(state['compiler_module'])
    compiled=torch.compile(Outer(inner),backend='eager',fullgraph=True)
    y=compiled(x);again=compiled(x)
    assert torch.equal(y,reference) and torch.equal(again,reference)
    assert torch.equal(tensors[0],x) and torch.equal(tensors[1],x+1) and flags[0].item()==1
    result=dict(schema='grpo31_original_M1_outer_inlined_registered_namespace_actual_CPU_fullgraph_v2',passed=True,
        Torch_version=torch.__version__,Torch_git_version=torch.version.git_version,old_guard_error=old_error,
        snapshot_freevars=list(snapshot.__code__.co_freevars),coherent_module=forward.__module__,all_outputs_exact=True,
        registered_copy_CPU_and_fake_dispatch=True,
        scope='CPU outer nn.Module→inlined inner MethodType with native op/tensors/flags snapshot closure; eager fullgraph compiler-origin only',
        V1_entry_only_fixture_reproduced_native_guard=False,native_vLLM_Marlin_FULLgraph_qualified=False,
        actual_operands=False,calibration=False,wholecycle=False,gain=False)
    with expected.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,scope=result['scope'])))

if __name__=='__main__':main()
