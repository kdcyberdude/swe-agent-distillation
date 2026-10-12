"""CPU-only controller identity/reporting-only inverse; ownership guards unchanged."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H=Path(__file__).parent
OLD=H/'baseline32k-large-banded-prefill-operation-controller-v1.py'
NEW=H/'baseline32k-large-banded-prefill-operation-controller-v2.py'
OUT=H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v2.json'
before="WORKER = HERE/'baseline32k-large-banded-prefill-operation-worker-v1.py'"
after="WORKER = HERE/'baseline32k-large-banded-prefill-operation-worker-v2.py'"
s=NEW.read_text();assert s.count(after)==1 and s.replace(after,before,1)==OLD.read_text()
checks=['exact_whole_controller_inverse_worker_identity_only']
old_tree,new_tree=ast.parse(OLD.read_text()),ast.parse(s)
for name in ['queue_and_lease_gate','run']:
    a=next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    b=next(n for n in new_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False)
    checks.append(name+'_source_AST_unchanged')
proof=json.loads((H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json').read_text())
assert proof['passed'] and proof['controller_sha256']==hashlib.sha256(OLD.read_bytes()).hexdigest()
checks.append('reuse_passed24_actual_ownFD_command_and_negative_proofs')
a=(H/'baseline32k-large-banded-prefill-operation-worker-v1.py').read_text();b=(H/'baseline32k-large-banded-prefill-operation-worker-v2.py').read_text()
for name in ['accurate','qualify_result']:
    aa=next(n for n in ast.parse(a).body if isinstance(n,ast.FunctionDef) and n.name==name)
    bb=next(n for n in ast.parse(b).body if isinstance(n,ast.FunctionDef) and n.name==name)
    assert ast.dump(aa,include_attributes=False)==ast.dump(bb,include_attributes=False);checks.append(name+'_numerical_gate_AST_unchanged')
for args,code in [([],0),(['--run'],1)]:
    result=subprocess.run([sys.executable,'-B',str(NEW),*args],capture_output=True,text=True,timeout=5)
    assert result.returncode==code;checks.append('defaultoff_missing_args_'+str(args))
record=dict(schema='baseline32k_large_banded_prefill_operation_controller_CPUproof_v2',passed=True,checks=checks,
    controller_sha256=hashlib.sha256(NEW.read_bytes()).hexdigest(),predecessor_sha256=hashlib.sha256(OLD.read_bytes()).hexdigest(),CPUproof_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    source_pair=[before,after],reused_ownFD_proof=dict(path=str(H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json'),sha256=hashlib.sha256((H/'baseline32k-large-banded-prefill-operation-controller-CPUproof-v1.json').read_bytes()).hexdigest()),
    GPU_Docker_queue_calls=0,scope='Only newworker identity; originalownership/copyruntime/bounds/cleanup/numericalgates byte-identical')
OUT.write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(dict(passed=True,checks=len(checks),controller_sha256=record['controller_sha256'])))
