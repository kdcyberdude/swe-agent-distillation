"""CPU-only nonfinite publication facade; exact reporting-only inverse to frozen v1."""
import ast
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import types

H=Path(__file__).parent
WORKER=H/'baseline32k-large-banded-prefill-long-shape-worker-v2.py'
OLD=H/'baseline32k-large-banded-prefill-long-shape-worker-v1.py'
CONTROLLER=H/'baseline32k-large-banded-prefill-long-shape-controller-v2.py'
OLD_CONTROLLER=H/'baseline32k-large-banded-prefill-long-shape-controller-v1.py'
OUT=H/'baseline32k-large-banded-prefill-long-shape-CPUproof-v2.json'
BEFORE="""                finite=finite and bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(r).all().item())
                squares.append(float(delta.square().sum().item()));reference_squares.append(float(r.square().sum().item()))"""
AFTER="""                finite=finite and bool(torch.isfinite(a).all().item()) and bool(torch.isfinite(r).all().item())
                if not finite:
                    return dict(finite=False,relative_L2=None,max_abs_error=None,reference_RMS=None,
                        max_error_over_reference_RMS=None,elements=B*S*H*D,chunk_query_rows=CHUNK_ROWS,
                        reference='SAME retained native BF16 control')
                squares.append(float(delta.square().sum().item()));reference_squares.append(float(r.square().sum().item()))"""
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
def pin(p):
    raw=p.read_bytes();return dict(path=str(p.resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
s=WORKER.read_text();prior=OLD.read_text();compile(s,str(WORKER),'exec')
check('whole_worker_reporting_only_inverse',s.count(AFTER)==1 and s.replace(AFTER,BEFORE,1)==prior)
c=CONTROLLER.read_text();oldc=OLD_CONTROLLER.read_text();before="WORKER = HERE/'baseline32k-large-banded-prefill-long-shape-worker-v1.py'";after="WORKER = HERE/'baseline32k-large-banded-prefill-long-shape-worker-v2.py'"
check('whole_controller_worker_identity_only_inverse',c.count(after)==1 and c.replace(after,before,1)==oldc)
compile(c,str(CONTROLLER),'exec')
spec=importlib.util.spec_from_file_location('long_nonfinite_packet',WORKER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
comparison=next(n for n in ast.walk(ast.parse(s)) if isinstance(n,ast.FunctionDef) and n.name=='comparison')
class Scalar:
    def __init__(self,value):self.value=value
    def item(self):return self.value
class Tensor:
    def __init__(self,values):self.values=values;self.shape=(1,1,1,1);self.dtype='BF16'
    def __getitem__(self,index):return self
    def float(self):return self
    def __sub__(self,other):return Tensor([x-y for x,y in zip(self.values,other.values)])
    def square(self):return Tensor([x*x for x in self.values])
    def sum(self):return Scalar(sum(self.values))
    def abs(self):return Tensor([abs(x) for x in self.values])
    def amax(self):return Scalar(max(self.values))
    def numel(self):return len(self.values)
class Finite:
    def __init__(self,values):self.values=values
    def all(self):return Scalar(all(math.isfinite(x) for x in self.values))
namespace=dict(torch=types.SimpleNamespace(bfloat16='BF16',isfinite=lambda t:Finite(t.values)),B=1,S=1,H=1,D=1,CHUNK_ROWS=128,deadline=lambda:None,math=math)
exec(compile(ast.Module(body=[comparison],type_ignores=[]),'<actual nested comparison>','exec'),namespace)
for label,a,r in [('native_nan',math.nan,1.),('candidate_nan',1.,math.nan),('native_inf',math.inf,1.),('candidate_negative_inf',1.,-math.inf)]:
    result=namespace['comparison'](Tensor([a]),Tensor([r]))
    check(label+'_returns_finite_false_with_null_metrics',result['finite'] is False and all(result[k] is None for k in ['relative_L2','max_abs_error','reference_RMS','max_error_over_reference_RMS']))
    check(label+'_JSON_allow_nan_false_serializes',json.loads(json.dumps(result,allow_nan=False))==result)
    check(label+'_numeric_gate_rejects_without_None_exception',m.agreement_ok(result) is False)
result=namespace['comparison'](Tensor([1.01]),Tensor([1.]))
check('finite_arithmetic_unchanged',result['finite'] is True and abs(result['relative_L2']-.01)<1e-12 and result['max_abs_error']==result['max_error_over_reference_RMS'])
check('finite_JSON_serializes',json.loads(json.dumps(result,allow_nan=False))==result)
priorproof=H/'baseline32k-large-banded-prefill-long-shape-CPUproof-v1.json'
check('reuse_frozen436_source_and_liveness_checks',pin(priorproof)['sha256']=='1ba05ff910ffe130334c53bada161ad1d9964aef23a149fd756ff06abee9b0c0' and json.loads(priorproof.read_text())['passed'] and json.loads(priorproof.read_text())['check_count']==436)
result=dict(schema='baseline32k_large_banded_prefill_long_shape_CPUproof_v2',passed=True,CPU_only=True,created_UTC=datetime.now(timezone.utc).isoformat(),checks=checks,check_count=len(checks),worker_source_pair=[BEFORE,AFTER],controller_source_pair=[before,after],source_pins=[pin(p) for p in [WORKER,OLD,CONTROLLER,OLD_CONTROLLER,Path(__file__),priorproof]],reused436_CPUproof=pin(priorproof),scope='Only nonfinite reporting serialization; finite arithmetic/reference/input/timing/memory/guard paths byte-identical; GPU outcomes held')
OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),receipt=str(OUT))))
