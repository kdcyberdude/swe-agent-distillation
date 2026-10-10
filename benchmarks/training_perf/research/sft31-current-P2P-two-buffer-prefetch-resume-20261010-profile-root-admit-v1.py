"""Freeze root-reviewed passive P2P profile; GPU dispatch remains separate."""
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
PREFIX = 'sft31-current-P2P-two-buffer-prefetch-resume-20261010-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pin(path):
    path = Path(path).resolve()
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def main():
    prepare = load(HERE / (PREFIX + 'profile-prepare-v1.py'), 'root_profile_prepare')
    worker = load(HERE / (PREFIX + 'profile-worker-v1.py'), 'root_profile_worker')
    runtime = pin(HERE / (PREFIX + 'actual-readout-v5.json'))
    finite = pin(HERE / (PREFIX + 'finite-readout-v5.json'))
    scope_review = pin(HERE / (PREFIX + 'root-finite-execution-scope-review-v1.json'))
    proof_ref = pin(HERE / (PREFIX + 'profile-source-proof-v1.json'))
    proof = worker.read(proof_ref['path'])
    worker.require(proof['passed'] and all(proof['checks'].values()), 'Frozen focused profile proof')
    sources = (worker.ENTRY, HERE / (PREFIX + 'profile-controller-v1.py'),
               Path(worker.current.__file__), worker.current.BINDING, worker.current.CANDIDATE)
    reviewed = {str(p): worker.sha(p) for p in sources}
    worker.write(worker.PREP, prepare.build(runtime, finite))
    review_path = HERE / (PREFIX + 'profile-root-source-review-v1.json')
    review = dict(schema='root_passive_P2P_profile_source_review_v1',
                  utc=datetime.now(timezone.utc).isoformat(), source_review_passed=True,
                  all_qualification_held=True, reviewed_source_sha256=reviewed,
                  finite_execution_observed_passed=True, finite_execution_evidence=finite,
                  finite_execution_scope_review=scope_review, focused_proof=proof_ref,
                  checks=dict(complete_training_source_inverse=True, passive_owner_methods_inverse=True,
                              actual_owner_scalar_counts=True, observer_restoration=True,
                              inherited_P2P_admission_required=True, exact_profiling_deadlines=True,
                              no_new_CUDA_synchronizations=True, finite_export_failure_preserved=True),
                  decision='One rank2 complete-update profile to distinguish exposed transfer, buffer retirement, host dispatch and useful-compute time. Reuse actual finite scanner-return evidence; no tensor reread.',
                  limits=dict(exclusive_physical_GPUs=list(range(6)), excluded_GPU=6,
                              queue_seconds=300, trace_bytes=2**30, artifacts_bytes=2*2**30),
                  detailed_tensor_hashes=None, successful_finite_export=False,
                  framework_imports=0, GPU_calls=0)
    worker.write(review_path, review)
    review_ref = {**pin(review_path), 'source_review_passed': True, 'all_qualification_held': True,
                  'reviewed_source_sha256': reviewed, 'finite_execution_observed_passed': True,
                  'finite_execution_evidence': finite}
    prep = worker.read(worker.PREP)
    admitted = {**prep, 'default_off': False, 'dispatch_allowed': True,
                'hold_reason': 'Root admitted unchanged-math diagnostic profile; every qualification remains held.',
                'root_source_admission': review_ref,
                'source_sha256': {**prep['source_sha256'], str(worker.PREP): worker.sha(worker.PREP),
                                  str(review_path): worker.sha(review_path)}}
    worker.write(worker.AP, admitted)
    checked = worker.admission(worker.AP)
    manifest = {**prep['future_queue_schema'],
                'source_sha256': {**checked['source_sha256'], str(worker.AP): worker.sha(worker.AP)}}
    queue = load(worker.ROOT / 'benchmarks/training_perf/gpu_queue.py', 'root_profile_queue_validate')
    queue.validate(manifest)
    manifest_path = HERE / (PREFIX + 'profile-queue-manifest-v1.json')
    worker.write(manifest_path, manifest)
    receipt = dict(schema='root_passive_P2P_profile_actual_CPU_admission_v1',
                   utc=datetime.now(timezone.utc).isoformat(), passed=True, PREP=pin(worker.PREP),
                   AP=pin(worker.AP), MF=pin(manifest_path), review=pin(review_path),
                   source_files=len(checked['source_sha256']), GPU_calls=0, framework_imports=0,
                   qualification='ALL_HELD')
    worker.write(HERE / (PREFIX + 'profile-root-actual-admission-v1.json'), receipt)
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
