"""CPU-only operation contract/result qualification proof; no Torch import."""
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H=Path(__file__).parent;WORKER=H/'baseline32k-large-banded-prefill-operation-worker-v1.py'
OUT=H/'baseline32k-large-banded-prefill-operation-CPUproof-v1.json'
spec=importlib.util.spec_from_file_location('short_op',WORKER);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
checks=[]
def check(name,value):
    assert value,name;checks.append(name)
metric=dict(finite=True,relative_L2=.001,normalized_quantiles=[0,.001,.002,.003,.004])
good=dict(closed=True,cases=[dict(case,passed=True,native_errors=[copy.deepcopy(metric) for _ in range(4)],candidate_errors=[copy.deepcopy(metric) for _ in range(4)]) for case in m.CASES],
    reference_sanity=dict(passed=True),mask_gate=dict(passed=True),repeat=dict(passed=True,reference_errors=[copy.deepcopy(metric) for _ in range(4)]),max_Torch_allocated_bytes=1)
check('complete_result_numerically_qualified',m.qualify_result(good))
for label,mutate in [('not_closed',lambda r:r.update(closed=False)),('missing_case',lambda r:r['cases'].pop()),
    ('native_FW_bad',lambda r:r['cases'][0]['native_errors'][0].update(relative_L2=.011)),
    ('candidate_dK_bad',lambda r:r['cases'][0]['candidate_errors'][2].update(relative_L2=.021)),
    ('significant_outlier_bad',lambda r:r['cases'][0]['candidate_errors'][3].update(normalized_quantiles=[0,0,0,0,.251])),
    ('nonfinite_bad',lambda r:r['cases'][0]['native_errors'][2].update(finite=False)),
    ('nan_bad',lambda r:r['cases'][0]['candidate_errors'][1].update(relative_L2=float('nan'))),
    ('repeat_bad',lambda r:r['repeat']['reference_errors'][1].update(relative_L2=.1)),
    ('reference_bad',lambda r:r['reference_sanity'].update(passed=False)),
    ('mask_gate_bad',lambda r:r['mask_gate'].update(passed=False)),
    ('allocated_bound_bad',lambda r:r.update(max_Torch_allocated_bytes=m.MAX_GPU_BYTES+1)),
    ('retained_failure_bad',lambda r:r.update(error='native error'))]:
    x=copy.deepcopy(good);mutate(x);check(label+'_rejects_despite_case_passed_flags',not m.qualify_result(x))
s=WORKER.read_text();tree=ast.parse(s);run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run')
reference=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='reference')
check('blocked_oracle_query_tile128','range(0, S, 128)' in ast.unparse(reference) and 'k0 = max(0, q0 - w + 1)' in ast.unparse(reference))
check('analytic_group2_VJP','dkc.reshape(B, 16, 2, k1 - k0, D).sum(2)' in ast.unparse(reference) and 'dvc.reshape(B, 16, 2, k1 - k0, D).sum(2)' in ast.unparse(reference))
operation=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='operation')
check('same_FP32_incoming_gradient_native_and_candidate',"incoming = values[3].to('cuda').transpose(1, 2)" in ast.unparse(operation))
check('TF32_disabled_native_backend_policy_unforced','torch.backends.cuda.matmul.allow_tf32 = False' in ast.unparse(tree) and 'torch.backends.cudnn.allow_tf32 = False' in ast.unparse(tree) and 'sdpa_kernel' not in s)
check('no_model_or_31K_case',max(c['S'] for c in m.CASES)==2049 and not any(t in s for t in ['from_pretrained','model.load','GPUFP64only']))
check('same_BF16_represented_QKV_for_two_routes',"to(torch.bfloat16).permute(0,2,1,3)" in s and 'operation(native._banded_sdpa_core,values,w)' in s and 'operation(candidate,values,w)' in s)
for args,code in [([],0),(['--run'],1),(['--expected-sm','12.0'],2)]:
    r=subprocess.run([sys.executable,'-B',str(WORKER),*args],capture_output=True,text=True,timeout=5)
    check('defaultoff_or_invalid_cli_'+str(args),r.returncode==code)
    if not args:check('defaultoff_no_framework_import',json.loads(r.stdout)['framework_imports']==0)
record=dict(schema='baseline32k_large_banded_prefill_operation_CPUproof_v1',passed=True,checks=checks,
    worker_sha256=hashlib.sha256(WORKER.read_bytes()).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    no_Torch_GPU_Docker_import_or_call=True,qualification='Pure result thresholds/source routing only; GPUFW/BW/nativebackend/reference runtime unknown')
OUT.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),worker_sha256=record['worker_sha256'])))
