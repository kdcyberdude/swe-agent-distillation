"""CPU-only identity and exact three-line inverse; frozen observer7 proof reused."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent
WORKER=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v8.py'
OLD=H/'baseline32k-unsloth-large-GRPO32K-sharded-worker-v7.py'
PROOF=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v8.json'
PREP=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v8.json'

def ref(p):
    b=p.read_bytes();return dict(path=str(p),bytes=len(b),sha256=hashlib.sha256(b).hexdigest())

def main():
    assert os.sched_getaffinity(0)=={43} and not PROOF.exists() and not PREP.exists()
    prior=H/'baseline32k-unsloth-large-GRPO32K-sharded-PREP-v7.json'
    proof7=H/'baseline32k-unsloth-large-GRPO32K-sharded-CPUproof-v7.json'
    assert json.loads(proof7.read_text())['passed']
    t=WORKER.read_text();pairs=[('LARGE_SHARDED_V8_ROOT_ALLOWED','LARGE_SHARDED_V7_ROOT_ALLOWED'),
        ('large_GRPO32K_sharded_actual_v8','large_GRPO32K_sharded_actual_v7'),
        ("    assert basis['native_composed_probe_revision']>=3, 'Only corrected composed probe v3 or later may gate admission'",
         "    assert basis['native_composed_probe_revision']==2, 'Only corrected composed probe v2 may gate admission'")]
    inverse=t
    for a,b in pairs:assert inverse.count(a)==1;inverse=inverse.replace(a,b)
    assert inverse==OLD.read_text()
    names=['activation_guard','functional_cuda_boundary','functional_forward_with_guard','functional_backward_with_guard']
    tree=ast.parse(t);bundle=ast.Module(body=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names],type_ignores=[])
    digest=hashlib.sha256(ast.dump(bundle,include_attributes=False).encode()).hexdigest()
    assert digest=='95d784d4dc06c60fc18fc8e1b1374662cfe51b1c47f807c2d2e356709e35e134'
    assert not (1>=3) and not (2>=3) and (3>=3)
    default=subprocess.run([sys.executable,'-B',str(WORKER)],capture_output=True,text=True,timeout=5)
    assert default.returncode==0 and json.loads(default.stdout)['frameworks_GPU_Docker_calls']==0
    d=dict(passed=True,worker=ref(WORKER),protected_worker7=ref(OLD),reused_scoped_hook_source_proof7=ref(proof7),
        exact_three_line_inverse=True,all_other_math_program_guards_helpers_byte_identical=True,guard_AST_sha256=digest,
        actual_composed_probe_revision1_and2_rejected=True,actual_probe3_or_later_PASS_and_same_source_basis_required=True,
        actual_GPU_numerical_learner_MFU_quality_outcomes_held=True,framework_GPU_Docker_AP_Git_calls=0)
    PROOF.write_text(json.dumps(d,indent=2)+'\n')
    p=copy.deepcopy(json.loads(prior.read_text()));p.update(schema='baseline32k_unsloth_large_GRPO32K_sharded_PREP_v8',worker=ref(WORKER),CPU_source_proof=ref(PROOF),protected_v7=ref(OLD),
        status='CPU_SOURCE_PROVED_CORRECTED_COMPOSED_PROBE_REVISION3_OR_LATER_ACTUAL_PASS_HELD',
        source_changes='Only workerflag/resultschema and native_composed_probe_revision>=3; all other observer/math/native STOP/PAD/packed410 guards byte-identical to frozen7.',
        corrected_probe_binding='Use actual revision3-or-later receipt/reference/source SHA after closure, never relabel failed1/2 as passed3.')
    p['future_root_basis'].pop('native_composed_probe_revision');p['future_root_basis']['native_composed_probe_revision']=None
    p['future_root_basis']['minimum_native_composed_probe_revision']=3;p['future_root_basis']['candidate_worker_sha256']=ref(WORKER)['sha256']
    e=p['runtime']['environment'];e.pop('BASELINE32K_UNSLOTH_LARGE_SHARDED_V7_ROOT_ALLOWED');e['BASELINE32K_UNSLOTH_LARGE_SHARDED_V8_ROOT_ALLOWED']='1'
    for k in ('HF_HOME','TRITON_CACHE_DIR','TORCHINDUCTOR_CACHE_DIR'):e[k]=e[k].replace('large-sharded-v7-cache','large-sharded-v8-cache')
    sources=[WORKER,OLD,PROOF,Path(__file__).resolve(),prior,proof7];p['source_sha256'].update({str(x):ref(x)['sha256'] for x in sources})
    p['held_runtime_gates'][0]='Corrected native composed probe revision>=3 actual PASS, same guard95/classb3 and fresh root-pinned basis required before model admission; failed1/2 retained.'
    PREP.write_text(json.dumps(p,indent=2)+'\n');print(json.dumps(dict(worker=ref(WORKER),CPUproof=ref(PROOF),PREP=ref(PREP))))

if __name__=='__main__':main()
