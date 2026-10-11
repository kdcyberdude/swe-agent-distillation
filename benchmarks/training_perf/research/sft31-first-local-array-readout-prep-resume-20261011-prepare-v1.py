"""Frozen source constructor only; no future capture artifact is inspected."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'sft31-first-local-array-readout-prep-resume-20261011-'
CAPTURE = HERE/'sft31-first-local-envelope-recovery-resume-20261011-preparation-v1.json'
CAPTURE_SHA = 'f6ec93b1f4d3ca936651ea517f61b741b15802894002194cbd165eb6f520d883'

def ref(path):
    raw = Path(path).read_bytes()
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build(proof=None):
    capture_ref = ref(CAPTURE)
    if capture_ref['sha256'] != CAPTURE_SHA: raise ValueError('Exact frozen recovered capture preparation')
    capture = json.loads(CAPTURE.read_bytes())
    reader_path = HERE/(PREFIX+'reader-v1.py')
    spec = importlib.util.spec_from_file_location('source_first_local_reader',reader_path)
    reader = importlib.util.module_from_spec(spec); spec.loader.exec_module(reader)
    ap = json.loads(Path(capture['arms']['candidate']['AP']['path']).read_bytes())
    policy_ref = ap['hardware_aware_placement']['policy']
    if ref(policy_ref['path']) != policy_ref: raise ValueError('Exact admitted policy metadata')
    policy = json.loads(Path(policy_ref['path']).read_bytes())
    owned = {str(HERE/(PREFIX+s)):ref(HERE/(PREFIX+s))['sha256'] for s in
        ('reader-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md','cost-v1.json')}
    refs = [capture_ref, policy_ref, ref(reader.ARRAY_SOURCE), ref(HERE/
        'sft31-placement-replay-gradient-qualification-policy-resume-20261011-array-reader-review-proof-v1.py')]
    return dict(schema='sft31_first_local_array_source_preparation_v1',default_off=True,
        source_preparation_passed=proof is not None and proof['passed'] is True,
        reader_sha256=ref(reader_path)['sha256'],owned_source_sha256=owned,
        source_refs=refs,capture_preparation=capture_ref,capture_contract=capture['capture_contract'],
        original_corpus=ap['original_corpus'],policy=policy,policy_ref=policy_ref,GPU_UUIDs=ap['GPU_UUIDs'],
        jobs={a:capture['arms'][a]['job_label'] for a in ('control','candidate')},
        jobs_root=str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'),
        limits=reader.LIMITS,qualification=reader.HOLDS,thresholds=dict(operation_acceptance=None,
            whole_gradient=None,significant_outlier=None),actual_arrays_inspected=False,
        paired_files=2,paired_components=40,control_rank=4,candidate_rank=5,
        future_command=[str(ROOT/'benchmarks/.venv/bin/python'),str(reader_path),'--run','--permit',
            str(HERE/(PREFIX+'root-permit-v1.json')),'--permit-sha256','{root_provided_permit_sha256}',
            '--output',str(HERE/(PREFIX+'root-readout-v1.json'))],
        root_permit_schema='sft31_first_local_array_root_permit_v1',
        source_proof=proof,dispatch_allowed=False)

def main():
    if os.sched_getaffinity(0) != {44} or os.environ.get('CUDA_VISIBLE_DEVICES') != '' or any(
        os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')):
        raise ValueError('CPU44/math1/empty CUDA source preparation')
    resource.setrlimit(resource.RLIMIT_AS,(2**30,)*2); signal.alarm(120)
    proof_path = HERE/(PREFIX+'proof-v1.json')
    proof = json.loads(proof_path.read_bytes()) if proof_path.exists() else None
    path = HERE/(PREFIX+'preparation-v1.json')
    if path.exists() and path.stat().st_mode & 0o222 == 0: raise ValueError('Never replace frozen preparation')
    with path.open('w') as handle: json.dump(build(proof),handle,indent=2,allow_nan=False); handle.write('\n')
    print('{"default_off":true,"actual_payload_bytes_read":0}')

if __name__ == '__main__': main()
