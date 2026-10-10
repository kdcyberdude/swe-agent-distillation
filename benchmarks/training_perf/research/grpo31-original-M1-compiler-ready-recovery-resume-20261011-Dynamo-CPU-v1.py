"""Default-off root CPU fullgraph compiler-origin screen; not native Marlin qualification."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys
from types import ModuleType

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-original-M1-compiler-ready-recovery-resume-20261011-'
CORE=H/(P+'core-v1.py');CORE_SHA='29a56676bc4c68d589e4ca36225e0b6867a9371238fbbf59ec174d69ce194c1e'

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true');parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if not args.run:
        if args.output:raise ValueError('Default-off no output')
        print('DEFAULT_OFF: root CPU46 admission required; framework imports0');return
    expected=H/(P+'root-Dynamo-CPU-result-v1.json')
    assert args.output==expected and not expected.exists() and expected==expected.resolve()
    assert os.sched_getaffinity(0)=={46} and os.environ['CUDA_VISIBLE_DEVICES']==''
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(45)
    raw=CORE.read_bytes();assert len(raw)<=32768 and hashlib.sha256(raw).hexdigest()==CORE_SHA
    core=ModuleType('_private_M1_CPU_namespace_source');core.__file__=str(CORE)
    exec(compile(raw,str(CORE),'exec'),core.__dict__)
    import torch  # Root separately runs CPU-only, in-memory tensors; no vLLM/Marlin imports.
    assert torch.version.git_version=='cf30153c4c131c8164ee7798e5022d810682e2cb'
    torch.set_num_threads(1)
    library=torch.library.Library('grpo31_M1_CPU_origin_probe_v1','DEF')
    library.define('snapshot(Tensor x, Tensor y, Tensor(a!) saved_x, Tensor(b!) saved_y) -> ()')
    library.impl('snapshot',lambda x,y,sx,sy:(sx.copy_(x),sy.copy_(y)) and None,'CPU')
    torch.library.register_fake('grpo31_M1_CPU_origin_probe_v1::snapshot')(lambda x,y,sx,sy:None)
    x=torch.arange(8,dtype=torch.bfloat16,device='cpu').reshape(1,8);sx=torch.empty_like(x);sy=torch.empty_like(x)
    def snapshot(a,b):torch.ops.grpo31_M1_CPU_origin_probe_v1.snapshot(a,b,sx,sy)
    native=ModuleType('_grpo31_M1_CPU_native_origin_fixture_v1');native.__dict__['torch']=torch
    sys.modules[native.__name__]=native
    source='def forward(x):\n    gate_up = torch.add(x,1)\n    return torch.mul(gate_up,2)\n'
    transformed=source.replace('    return torch.mul(gate_up,2)','    _m1_snapshot(x,gate_up)\n    return torch.mul(gate_up,2)')
    exec(compile(source,'<native_style_M1_BF16_forward>','exec'),native.__dict__)
    old_globals=dict(native.__dict__,_m1_snapshot=snapshot)
    exec(compile(transformed,'<native_style_M1_BF16_forward>:old_copy','exec'),old_globals)
    old_error=None
    try:torch.compile(old_globals['forward'],backend='eager',fullgraph=True)(x)
    except Exception as error:
        old_error=repr(error);assert '_m1_snapshot' in old_error and ('AttributeError' in old_error or 'CLOSURE_MATCH' in old_error)
    else:raise AssertionError('Old copied native globals did not reproduce compiler-origin guard failure')
    torch._dynamo.reset()
    state={};namespace=core.compiler_namespace(native.forward,snapshot,state)
    exec(compile(transformed,'<native_style_M1_BF16_forward>:registered_private','exec'),namespace)
    forward=namespace['forward'];assert forward.__globals__ is sys.modules[forward.__module__].__dict__
    compiled=torch.compile(forward,backend='eager',fullgraph=True)
    y=compiled(x);again=compiled(x)
    assert torch.equal(y,again) and torch.equal(y,(x+1)*2) and torch.equal(sx,x) and torch.equal(sy,x+1)
    result=dict(schema='grpo31_original_M1_registered_private_namespace_actual_CPU_fullgraph_v1',passed=True,
        Torch_version=torch.__version__,Torch_git_version=torch.version.git_version,old_guard_error=old_error,
        coherent_module=forward.__module__,all_outputs_exact=True,registered_copy_CPU_and_fake_dispatch=True,
        scope='CPU in-memory native-style BF16 add/copy/multiply; backend eager fullgraph compiler-origin only',
        native_vLLM_Marlin_FULLgraph_qualified=False,actual_operands=False,calibration=False,wholecycle=False,gain=False)
    with expected.open('x') as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(dict(passed=True,scope=result['scope'])))
if __name__=='__main__':main()
