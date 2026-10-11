"""Review targeted native hooks, then admit each original capture arm separately."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT / 'benchmarks/training_perf/research'
P = 'sft31-first-local-envelope-recovery-root-resume-20261011-'
Q = 'sft31-first-local-envelope-recovery-resume-20261011-'
PREP_SHA = 'f6ec93b1f4d3ca936651ea517f61b741b15802894002194cbd165eb6f520d883'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    path.chmod(0o444)
    return ref(path)


def review(prep):
    old_path = H / 'sft31-first-local-root-resume-20261011-review-v1.json'
    previous = json.loads(old_path.read_bytes())
    assert previous['source_review_passed'] and not previous['blockers']
    assert all(prep['source_sha256'][p] == sha for p, sha in previous['reviewed_source_sha256'].items())
    assert len(prep['source_sha256']) == 712
    total = 0
    for name, digest in prep['source_sha256'].items():
        path = Path(name)
        before = path.stat()
        assert path.resolve() == path and not path.is_symlink() and before.st_size <= 12 * 2**20
        total += before.st_size
        assert total <= 64 * 2**20 and hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        after = path.stat()
        identity = lambda s: (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        assert identity(before) == identity(after), name
    proof = json.loads((H / (Q + 'source-proof-v1.json')).read_bytes())
    worker = load(H / (Q + 'worker-v1.py'), '_root_targeted_native_worker')
    assembly = load(H / (Q + 'assemble-v1.py'), '_root_targeted_native_assembly')
    assert worker._inverse == worker._original and assembly._inverse == assembly._original
    observer = load(H / (Q + 'observer-v1.py'), '_root_recovery_observer')
    assert all(m._alias_inverse == m._original_alias for m in (worker, assembly, observer))
    assert prep['cost'] == worker.COST and prep['qualification'] == worker.QUALIFICATION
    assert worker.COST['observer_clone_bytes_per_arm'] == 279289856
    assert worker.COST['artifact_bytes_per_arm'] == 384 * 2**20
    record = dict(source_review_passed=True, blockers=[], all_qualification_held=True,
        reviewed_source_sha256=prep['source_sha256'], root_complete_source_rehash_passed=True,
        source_count=712, source_bytes=total, source_preparation=ref(H / (Q + 'preparation-v1.json')),
        reused_source_proof=ref(H / (Q + 'source-proof-v1.json')),
        reused_endpoint_review=ref(old_path), source_proof_record=proof,
        root_review='Recovery passes the actual outer plan into Capture and explicitly joins candidate placement witness to original example4 corpus repo; native40 components and arithmetic/checkpoint body inverse preserved. Backward replay excluded, incoming gradient returned unchanged, clones retired after Adam/barrier/device sync and successful export.',
        actual_extra_GPU_fit=None, numerical_qualified=False, quality_qualified=False,
        GPU_or_checkpoint_actions=0, utc=datetime.now(timezone.utc).isoformat())
    write(H / (P + 'review-v1.json'), record)
    write(H / (P + 'cost-v1.json'), dict(schema='sft31_root_numerical_capture_cost_v1',
        approved=True, root_authorized=True, limits=worker.COST,
        decision='Locate the first original forward or immediate VJP divergence for example4 before independent represented-input contraction references',
        why_cheaper_evidence_insufficient='Existing retained gradients identify crossarchitecture differences but omit the incoming operands and earliest local forward divergence',
        paired_arms=2, paired_artifact_bytes_max=768 * 2**20, paired_queue_seconds_max=600,
        captures_excluded_from_performance=True, no_quality_or_performance_promotion=True))
    print(json.dumps(dict(source_review_passed=True, source_count=712, source_bytes=total)))


def arm(prep, name):
    checked = json.loads((H / (P + 'review-v1.json')).read_bytes())
    assert checked['root_complete_source_rehash_passed'] and checked['reviewed_source_sha256'] == prep['source_sha256']
    status = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status']))
    assert status['sensing_error'] is None and not status['running'] and not status['pending'] and not status['orphaned_jobs']
    assert all(status['availability'][str(i)][0] == 'free' for i in range(6))
    earned_ref = prep['arms'][name]['AP']
    assert ref(Path(earned_ref['path'])) == earned_ref
    earned = json.loads(Path(earned_ref['path']).read_bytes())
    authority = dict(schema='sft31_root_numerical_capture_current_authority_v1', passed=True,
        GPU_UUIDs=earned['GPU_UUIDs'], GPUs=list(range(6)), exclusive_six_GPU=True,
        no_competing_GPU_work=True, unresolved_ownership=False, CPU_threads=24, worker_threads=4,
        checkpoint_identity=earned['checkpoint_identity'], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        created_utc=datetime.now(timezone.utc).isoformat(), actual_owner_and_lease_snapshot=status,
        scope='Fresh availability; original exclusive leases required before child work')
    inputs = dict(schema='sft31_root_numerical_dispatch_inputs_v1', arm=name, refs=dict(
        root_source_review=ref(H / (P + 'review-v1.json')),
        root_cost=ref(H / (P + 'cost-v1.json')),
        current_authority=write(H / (P + 'authority-' + name + '-v1.json'), authority)))
    input_path = H / (Q + 'root-inputs-' + name + '-v1.json')
    write(input_path, inputs)
    argv = prep['future_assembly_commands'][name]
    assert argv[-1] == str(input_path)
    subprocess.run(argv, check=True, timeout=45)
    print(json.dumps(dict(arm=name, source_admission_complete=True, queue_dispatch=False,
        manifest=str(H / (Q + 'queue-manifest-' + name + '-v1.json')))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('review', 'control', 'candidate'))
    action = parser.parse_args().action
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    path = H / (Q + 'preparation-v1.json')
    assert ref(path)['sha256'] == PREP_SHA
    preparation = json.loads(path.read_bytes())
    if action == 'review':
        review(preparation)
    else:
        arm(preparation, action)
