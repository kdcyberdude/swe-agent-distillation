"""Held constructor: exact parent702 closure plus narrow envelope successor sources."""
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-first-local-envelope-recovery-resume-20261011-'
OLD = 'sft31-placement-replay-first-local-divergence-prep-resume-20261011-'

def ref(path):
    raw = Path(path).read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module); return module

def build(proof=None):
    old_path = HERE/(OLD+'preparation-v1.json'); old_ref = ref(old_path)
    if old_ref['sha256'] != '978881278a30df1a689c3c1f4fbbe9272e3356ea4d275653e1162044de5328bf':
        raise ValueError('Exact failed first-local PREP retained')
    prep = deepcopy(json.loads(old_path.read_bytes()))
    worker = load(HERE/(PREFIX+'worker-v1.py'), 'envelope_recovery_source_worker')
    own = [HERE/(PREFIX+s) for s in ('worker-v1.py', 'observer-v1.py', 'controller-v1.py',
        'assemble-v1.py', 'prepare-v1.py', 'source-proof-v1.py', 'guide-v1.md', 'cost-v1.json')]
    owned = {str(path): ref(path)['sha256'] for path in own}
    old_proof = ref(HERE/(OLD+'source-proof-v1.json'))
    owned[old_ref['path']] = old_ref['sha256']; owned[old_proof['path']] = old_proof['sha256']
    prep['owned_source_sha256'].update(owned); prep['source_sha256'].update(owned)
    prep['schema'] = 'sft31_first_local_envelope_recovery_source_preparation_v1'
    if prep['cost'] != worker.COST:
        raise ValueError('Unchanged clone/artifact/native resource envelope')
    for arm in ('control', 'candidate'):
        prep['arms'][arm]['job_label'] = 'sft31_first_local_divergence_capture_'+arm+'_envelope_recovery_resume_20261011_v1'
    prep['future_root_APs'] = {arm: str(path) for arm, path in worker.APS.items()}
    prep['future_commands'] = {arm: [str(HERE.parents[2]/'benchmarks/.venv/bin/python'),
        str(worker.ENTRY), '--run', '--plan', str(worker.APS[arm]), '--mode', 'candidate',
        '--output', '{absolute_root_output}'] for arm in ('control', 'candidate')}
    prep['future_assembly_commands'] = {arm: [str(HERE.parents[2]/'benchmarks/.venv/bin/python'),
        str(HERE/(PREFIX+'assemble-v1.py')), '--run', '--arm', arm,
        '--inputs', str(HERE/(PREFIX+'root-inputs-'+arm+'-v1.json'))] for arm in ('control', 'candidate')}
    prep['envelope_recovery'] = dict(predecessor=old_ref, preserved_source_proof=old_proof,
        runtime_binding_changes=['Capture receives admitted outer plan rather than inherited mathematical base plan',
            'Candidate unchanged placement witness joins exact policy/example4 and original corpus repo before observer hooks'],
        observer_arithmetic_lifetime_export_unchanged=True, tensor_math_endpoint_order_cost_unchanged=True,
        failed_predecessor_actual_not_recovered=True, new_C0success_required=True)
    prep['source_preparation_passed'] = proof is not None and proof['source_review_passed'] is True
    prep['author_proof'] = proof
    return prep

def main():
    if os.sched_getaffinity(0) != {44} or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(
        os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')):
        raise ValueError('CPU44/empty CUDA/math1 source preparation')
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30)); signal.alarm(120)
    proof_path = HERE/(PREFIX+'source-proof-v1.json')
    proof = json.loads(proof_path.read_bytes()) if proof_path.exists() else None
    value = build(proof); target = HERE/(PREFIX+'preparation-v1.json')
    if target.exists() and target.stat().st_mode & 0o222 == 0:
        raise ValueError('Never replace frozen PREP')
    with target.open('w') as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(default_off=True, source_files=len(value['source_sha256']), dispatch_allowed=False)))

if __name__ == '__main__': main()
