"""Stdlib-only source/default-off/mask proof; no CUDA or numerical qualification."""
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
WORKER=HERE/'baseline32k-large-D512-efficient-attention-operation-worker-v1.py'
OUT=HERE/'baseline32k-large-D512-efficient-attention-operation-CPUproof-v1.json'
raw=WORKER.read_bytes();tree=ast.parse(raw);compile(tree,str(WORKER),'exec')
functions={n.name:n for n in tree.body if isinstance(n,ast.FunctionDef)}
namespace={}
for name in ('allowed_pairs','validate_identity'):
    exec(compile(ast.Module(body=[functions[name]],type_ignores=[]),str(WORKER),'exec'),namespace)
checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name)
def rejects(name,*args):
    try:namespace['validate_identity'](*args)
    except AssertionError:checks.append(name)
    else:raise AssertionError(name)
ident='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67'
namespace['validate_identity'](ident,(12,0),ident,(12,0),1)
namespace['validate_identity'](ident,(8,9),ident[4:].upper(),(8,9),1)
checks.append('UUID normalization matches accepted native worker source convention')
rejects('wrong UUID rejected',ident,(12,0),'GPU-bad',(12,0),1)
rejects('wrong architecture rejected',ident,(12,0),ident,(8,9),1)
rejects('extra visible GPU rejected',ident,(12,0),ident,(12,0),2)
rejects('unqualified architecture rejected',ident,(9,0),ident,(9,0),1)
case=dict(Q=64,K=96,query_offset=32,valid_key_start=4,valid_key_end=92)
m=namespace['allowed_pairs'](case)
check('causal absolute offset includes key32 for query0',m[0][32] and not m[0][33])
check('left padded keys excluded',not any(m[0][:4]))
check('right padded keys excluded',not any(row[92] or row[95] for row in m))
check('unequal lengths preserve bottom-right offset',m[63][91] and not m[63][92])
check('all declared query rows have valid attention',all(any(row) for row in m))
q1=namespace['allowed_pairs'](dict(Q=1,K=129,query_offset=128,valid_key_start=0,valid_key_end=129))
check('cached Q1 sees all passed keys',all(q1[0]))
run=functions['run'];imports=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom))]
check('framework imports only in explicit run',not any((isinstance(n,ast.Import) and any(x.name=='torch' for x in n.names)) or (isinstance(n,ast.ImportFrom) and n.module and n.module.startswith('torch')) for n in imports))
text=raw.decode()
for name,token in [('efficient only','sdpa_kernel(backends=[SDPBackend.EFFICIENT_ATTENTION])'),('math disabled','assert not torch.backends.cuda.math_sdp_enabled()'),('scale1 dropout0 GQAfalse','is_causal=False,scale=1.0,dropout_p=0.0,enable_gqa=False'),('repeat KV8','repeat_interleave(8,1)'),('native original KV gradient retained','y.backward(incoming)'),('grouped KV sum witness','reshape(x.shape[0],4,8,x.shape[2],512).sum(2)'),('no artificial masked-row removal',"'No all-masked query rows in this declared contract'"),('120s cap','LIMIT_SECONDS = 120'),('GPU2GiB cap','MAX_GPU_BYTES = 2 * 2**30'),('short score references only',"scores=q @ k.repeat_interleave(8,1).transpose(-2,-1)")]:
 check(name,token in text)
check('no model imports or source mutation',not any(x in text for x in ('transformers','unsloth','docker','torch.save','torch.load')))
check('no large31K operation allocation',not any(isinstance(n,ast.Constant) and n.value in (30720,31488,31744,32768) for n in ast.walk(run)))
completed=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
check('default-off executes without framework',completed.returncode==0 and json.loads(completed.stdout)==dict(default_off=True,GPU_calls=0,framework_imports=0))
check('predeclared numerical thresholds unchanged',all(x in text for x in ('forward_relative_L2=.01','gradient_relative_L2=.02','maximum_absolute_error_over_reference_RMS=.25')))
report=dict(schema='baseline32k_large_D512_efficient_CPUproof_v1',passed=True,
    created_UTC=datetime.now(timezone.utc).isoformat(),worker_sha256=hashlib.sha256(raw).hexdigest(),
    CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),checks=checks,
    source_AST_parse=True,default_off=True,no_framework_imports=True,no_GPU_calls=True,
    qualifications=dict(actual_CUDA=False,reference_numerics=False,backend_eligibility=False,
                        finite_FW_BW=False,training_quality=False,performance=False))
OUT.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(passed=True,checks=len(checks),output=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
