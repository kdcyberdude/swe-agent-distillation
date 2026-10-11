"""CPU-only actual guard/private-launch/controller route proof; no tensors."""
import ast
import copy
import importlib.util
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import FunctionType, ModuleType, SimpleNamespace

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-tuning-'
def load(name, suffix):
    spec = importlib.util.spec_from_file_location(name, HERE/(PREFIX+suffix))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module


def run():
    began = time.monotonic(); checks = []; mutations = []
    def check(ok, name):
        if not ok: raise ValueError(name)
        checks.append(name)
    worker = load('proof_tuning_worker', 'worker-v1.py')
    operation = worker.operation
    builder = load('proof_tuning_builder', 'PREP-build-v1.py')
    controller = load('proof_tuning_controller', 'controller-v1.py')
    root = load('proof_tuning_root', 'root-v1.py')
    plan = builder.build(include_proof=False)
    admitted = dict(plan, default_off=False, dispatch_allowed=True, root_admission=dict(review={}, attempt_id='0'*32, admitted=True))
    check(worker.validate_plan(plan, admitted) is admitted, 'Actual unchanged fixture/masked-full/nonzero-tail/protected launch guard')
    oracle_calls = [n for n in ast.walk(ast.parse(inspect.getsource(operation.run))) if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute) and n.func.attr == 'fp32_reference']
    check(operation.POLICY is operation.old.POLICY and len(oracle_calls) == 1, 'Original policy and one original oracle call shared across launches')
    check([x[1:] for x in operation.GEOMETRIES] == [(64,64,8),(32,32,4),(32,64,4)], 'Only three reasoned launch geometries')
    check(worker.run.__code__ is worker.old.run.__code__ and worker.identity_gate.__code__ is worker.old.identity_gate.__code__, 'Original loading/finite/case/cleanup/queue identity runtime code')
    check(controller.main.__code__ is controller.old.main.__code__ and root.admit.source_inverse_verified, 'Original controller code and exact root timeout route inverse')
    check(root.admit.__globals__['worker'] is root.worker and root.admit.__globals__['PREFIX'] == PREFIX, 'Actual root private admission endpoint namespace')
    class LeaseBoundary(Exception): pass
    admissions=[]; leases=[]
    def retained_admission(path): admissions.append(path); return admitted
    def lease_boundary(lab, UUIDs): leases.append(UUIDs); raise LeaseBoundary()
    base=ModuleType('pm_sft_pcie_controller_v1');base.LAB=worker.ROOT/'grpo_workstation_lab';base.inherited_leases=lease_boundary
    previous_base=sys.modules.get(base.__name__);previous_argv=sys.argv
    sys.modules[base.__name__]=base
    try:
        with tempfile.TemporaryDirectory(prefix='tuning-CPU-prefix-') as temporary:
            scope=dict(controller.main.__globals__,worker=SimpleNamespace(AP=worker.AP,admission=retained_admission,require=worker.require))
            dispatch=FunctionType(controller.main.__code__,scope,'actual_controller_prefix')
            sys.argv=[str(HERE/(PREFIX+'controller-v1.py')),'--run','--output',str(Path(temporary)/'output')]
            try: dispatch()
            except LeaseBoundary: pass
            else: raise ValueError('Controller did not stop at inherited lease boundary')
        check(admissions==[worker.AP] and leases==[admitted['GPU_UUIDs']], 'Actual inherited controller startup reaches seven-FD boundary through new admission route')
    finally:
        sys.argv=previous_argv
        if previous_base is None:sys.modules.pop(base.__name__,None)
        else:sys.modules[base.__name__]=previous_base
    for key in plan:
        changed = copy.deepcopy(admitted)
        if key in ('default_off', 'dispatch_allowed'): changed[key] = not changed[key]
        else: changed[key] = '__invalid__' if changed[key] is None else None
        try: worker.validate_plan(plan, changed)
        except (ValueError, TypeError, KeyError): mutations.append(key)
        else: raise ValueError('Protected plan mutation accepted: '+key)
    class Tensor:
        def __init__(self, shape): self.shape=shape; self.dtype='BF16'; self.device=SimpleNamespace(type='cuda')
        def is_contiguous(self): return True
        def stride(self): return (self.shape[1]*self.shape[2],self.shape[2],1)
    device = SimpleNamespace(type='cuda'); operands = [Tensor((8,212,32212)) for _ in range(4)] + [Tensor((8,212,512)) for _ in range(2)]
    for value in operands: value.device=device
    calls=[]
    class Kernel:
        def __getitem__(self, grid):
            def invoke(*args, **kw): calls.append((grid,kw)); return SimpleNamespace()
            return invoke
    torch = SimpleNamespace(bfloat16='BF16',float32='FP32',empty=lambda *a,**kw:SimpleNamespace(),empty_like=lambda *a,**kw:SimpleNamespace())
    for geometry in operation.GEOMETRIES:
        result = operation.contraction(torch,Kernel(),geometry)(*operands)
        grid,meta=calls[-1]; _,bm,bn,warps=geometry
        check(grid==((32212+bm-1)//bm,512//bn) and meta==dict(BM=bm,BN=bn,BK=32,num_warps=warps,enable_fp_fusion=False,enable_reflect_ftz=False) and len(result)==2,'Actual private launch/grid inverse '+geometry[0])
    try: operation.contraction(torch,Kernel(),('bad',32,32,8))
    except ValueError: checks.append('Unregistered launch rejected')
    else: raise ValueError('Unexpected launch accepted')
    check(not any(n in sys.modules for n in ('torch','triton','pynvml','cupy')), 'No tensor/framework/native API modules imported')
    for suffix in ('worker-v1.py','controller-v1.py','root-v1.py','operation-v1.py'):
        for args in ([], ['--help']) if suffix!='operation-v1.py' else ([],):
            p=subprocess.run([sys.executable,'-B',str(HERE/(PREFIX+suffix)),*args],capture_output=True,text=True,timeout=10,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
            check(p.returncode==0 and ('default_off' in p.stdout if not args else 'usage:' in p.stdout),'Actual defaultoff/help '+suffix+str(args))
    files=[HERE/(PREFIX+n+'-v1.py') for n in builder.SOURCE_NAMES]
    proof=dict(schema='baseline32k_fused_launch_tuning_CPUproof_v1',passed=True,checks=checks,protected_mutations=mutations,
        check_count=len(checks),mutation_count=len(mutations),seconds=time.monotonic()-began,GPU_calls=0,framework_imports=0,
        fixture_payload_reads=0,authority_calls=0,source_sha256={str(p):worker.sha(p) for p in files},
        kernel_source_sha256=operation.KERNEL_SHA,actual_numerical_or_performance_qualified=False)
    proof_path=HERE/(PREFIX+'CPUproof-v1.json');worker.write(proof_path,proof)
    worker.write(worker.PREP,builder.build())
    print(json.dumps(dict(passed=True,checks=len(checks),mutations=len(mutations),seconds=proof['seconds'],proof_sha256=worker.sha(proof_path),PREP_sha256=worker.sha(worker.PREP))))


if __name__=='__main__': run()
