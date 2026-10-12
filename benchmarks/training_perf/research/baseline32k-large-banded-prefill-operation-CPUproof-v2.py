"""CPU-only reporting delta proof; one large CPU order-statistics fixture."""
import ast
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import resource
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['OMP_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
H=Path(__file__).parent
OLD=H/'baseline32k-large-banded-prefill-operation-worker-v1.py'
NEW=H/'baseline32k-large-banded-prefill-operation-worker-v2.py'
OUT=H/'baseline32k-large-banded-prefill-operation-CPUproof-v2.json'
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
s=NEW.read_text();tree=ast.parse(s);helper=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='report_quantiles')
helper_text=ast.get_source_segment(s,helper)+'\n\n\n'
before='quantiles=torch.quantile(scaled,torch.tensor([.5,.9,.99,.999,1.],dtype=torch.float64)).tolist()'
after='quantiles=report_quantiles(torch,scaled)'
inverse=s.replace(helper_text,'',1).replace(after,before,1)
check('exact_whole_worker_inverse_reporting_helper_and_call_only',inverse==OLD.read_text())
check('original_qualification_metrics_tolerances_reference_cuda_and_inputs_unchanged',all(ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False) for a,b in zip(ast.parse(OLD.read_text()).body[:-1],[n for n in tree.body[:-1] if n is not helper]) if not (isinstance(a,ast.FunctionDef) and a.name=='run')))
spec=importlib.util.spec_from_file_location('reporting2',NEW);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
assert not torch.cuda.is_initialized()
# Clone only the routing threshold for a CPU small-fixture evaluation of SAME
# kthvalue/interpolation body. Original worker branch remains unchanged.
forced=ast.parse(ast.unparse(helper)).body[0]
branch=next(n for n in forced.body if isinstance(n,ast.If));branch.test.comparators[0]=ast.Constant(0)
ns={'math':math};exec(compile(ast.fix_missing_locations(ast.Module(body=[forced],type_ignores=[])),'<CPU forced kthvalue report branch>','exec'),ns)
small=[]
for count in (1,2,7,31,97,128,1024):
    generator=torch.Generator(device='cpu').manual_seed(20261013+count)
    x=torch.rand(count,generator=generator,dtype=torch.float64)
    reference=torch.quantile(x,torch.tensor([.5,.9,.99,.999,1.],dtype=torch.float64)).tolist()
    unchanged=m.report_quantiles(torch,x);kth=ns['report_quantiles'](torch,x)
    check('eligible_small_original_branch_exact_'+str(count),unchanged==reference)
    worst=max(abs(a-b) for a,b in zip(kth,reference))
    check('forced_same_kth_body_matches_eligible_quantile_'+str(count),worst<=4*torch.finfo(torch.float64).eps)
    small.append(dict(count=count,dtype=str(x.dtype),kth_vs_quantile_max_abs=worst))
# Monotonic arange values are exact Float32 integers through2^24 inclusive.
# Never call oversized torch.quantile: it sorts before failing its limit.
count=(1<<24)+1;began=time.monotonic();x=torch.arange(count,dtype=torch.float32,device='cpu')
actual=m.report_quantiles(torch,x);expected=[p*(count-1) for p in [.5,.9,.99,.999,1.]]
check('above_2power24_all_elements_exact_orderstats',all(abs(a-b)<=1e-9 for a,b in zip(actual,expected)))
check('large_max_uses_entire_array',actual[-1]==float(1<<24))
check('CPU_only_no_CUDA_initialization',x.device.type=='cpu' and not torch.cuda.is_initialized())
peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
check('peak_RSS_under_2GiB',peak<2*2**30/1024)
record=dict(schema='baseline32k_large_banded_prefill_operation_CPUproof_v2',passed=True,checks=checks,
    worker_sha256=hashlib.sha256(NEW.read_bytes()).hexdigest(),predecessor_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_delta=dict(helper=helper_text,before=before,after=after),
    CPU_runtime=dict(torch_version=torch.__version__,git_version=torch.version.git_version,interpreter=os.sys.executable,threads=torch.get_num_threads(),CUDA_initialized=torch.cuda.is_initialized(),peak_RSS_KiB=peak),
    small_fixtures=small,large_fixture=dict(count=count,dtype='torch.float32',bytes=count*4,actual=actual,expected=expected,seconds=time.monotonic()-began,oversized_torch_quantile_called=False),
    deployed_limit_source=dict(commit='cf30153c4c131c8164ee7798e5022d810682e2cb',path='aten/src/ATen/native/Sorting.cpp',lines=[269,270,271],URL='https://raw.githubusercontent.com/pytorch/pytorch/cf30153c4c131c8164ee7798e5022d810682e2cb/aten/src/ATen/native/Sorting.cpp',constraint='sorted last dimension<=1<<24; supplied root primary-source review'),
    scope='Reporting exact order statistics only. Proof runtime may differ from consumerTorch2.13; no CUDA/model/reference/kernel arithmetic or qualification tolerance changed.')
OUT.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),large_seconds=record['large_fixture']['seconds'],RSS_KiB=peak,worker_sha256=record['worker_sha256'])))
