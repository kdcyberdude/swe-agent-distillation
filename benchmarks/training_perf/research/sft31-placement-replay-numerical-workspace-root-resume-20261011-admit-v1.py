"""Review the workspace-only delta, then issue a fresh serialized arm admission."""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'sft31-placement-replay-numerical-workspace-root-resume-20261011-'
Q = 'sft31-placement-replay-numerical-root-dispatch-workspace-resume-20261011-'
OLD = 'sft31-placement-replay-numerical-root-dispatch-prep-resume-20261011-'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def write(path, value):
    with path.open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False); handle.write('\n')
    path.chmod(0o444)
    return ref(path)


def review(prep, prep_ref):
    prior = json.loads((H/(OLD+'preparation-v1.json')).read_bytes())
    independent_path = H/'sft31-placement-replay-numerical-root-independent-resume-20261011-review-v1.json'
    independent = json.loads(independent_path.read_bytes())
    assert independent['source_review_passed'] and not independent['blockers']
    assert independent['reviewed_source_sha256'] == prior['source_sha256']
    assert all(prep['source_sha256'][key] == value for key, value in prior['source_sha256'].items())
    assert len(prep['source_sha256']) == 686 and len(prior['source_sha256']) == 680
    for key in ('cost', 'qualification', 'capture_contract', 'expected_counts'):
        assert prep[key] == prior[key]
    expected_changes = [(OLD, Q)]
    for suffix in ('worker-v1.py', 'controller-v1.py', 'assemble-v1.py'):
        alias_path = H/(Q+suffix)
        tree = ast.parse(alias_path.read_bytes())
        assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
            and any(isinstance(target, ast.Name) and target.id == '_alias_changes' for target in node.targets))
        changes = ast.literal_eval(assignment.value)
        expected = list(expected_changes)
        if suffix == 'assemble-v1.py':
            expected += [("return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,",
                "return dict(label=plan['job_label'],kind='diagnostic',diagnostic_timing=True,\n        environment={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},"),
                ("    queue=load(HERE.parent/'gpu_queue.py','pure_original_queue_manifest_validation')",
                "    require(job.get('environment')=={'CUBLAS_WORKSPACE_CONFIG':':4096:8'},'Exact inherited pre-CUDA centered workspace')\n    queue=load(HERE.parent/'gpu_queue.py','pure_original_queue_manifest_validation')")]
        assert changes == tuple(expected)
        source = (H/(OLD+suffix)).read_text()
        for before, after in changes:
            assert source.count(before) == 1 and after not in source
            source = source.replace(before, after, 1)
        for before, after in reversed(changes): source = source.replace(after, before, 1)
        assert source == (H/(OLD+suffix)).read_text()
    total = 0
    for name, digest in prep['source_sha256'].items():
        path = Path(name); before = path.stat()
        assert before.st_size <= 12*2**20
        total += before.st_size; assert total <= 64*2**20
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        after = path.stat()
        identity = lambda stat: (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
        assert identity(before) == identity(after), name
    result = dict(source_review_passed=True, blockers=[], all_qualification_held=True,
        reviewed_source_sha256=prep['source_sha256'], root_complete_source_rehash_passed=True,
        source_count=len(prep['source_sha256']), source_bytes=total, source_preparation=prep_ref,
        reused_independent_review=ref(independent_path), delta='Only fresh dispatch identities and exact cuBLAS workspace environment',
        unchanged_contracts=['capture mathematics', 'native centered workspace predicate', 'checkpoint and examples',
            'Adam and reduction', 'resource limits', 'qualification holds', 'lease and cleanup'],
        utc=datetime.now(timezone.utc).isoformat(), GPU_or_checkpoint_actions=0)
    write(H/(P+'review-v1.json'), result)
    print(json.dumps(dict(source_review_passed=True, source_count=len(prep['source_sha256']), source_bytes=total)))


def arm(prep, name):
    checked = json.loads((H/(P+'review-v1.json')).read_bytes())
    assert checked['root_complete_source_rehash_passed'] and checked['reviewed_source_sha256'] == prep['source_sha256']
    status = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT/'benchmarks/training_perf/gpu_queue.py'), 'status']))
    assert status['sensing_error'] is None and not status['running'] and not status['pending'] and not status['orphaned_jobs']
    assert all(status['availability'][str(index)][0] == 'free' for index in range(6))
    earned_ref = prep['arms'][name]['AP']; assert ref(Path(earned_ref['path'])) == earned_ref
    earned = json.loads(Path(earned_ref['path']).read_bytes())
    authority = dict(schema='sft31_root_numerical_capture_current_authority_v1', passed=True,
        GPU_UUIDs=earned['GPU_UUIDs'], GPUs=list(range(6)), exclusive_six_GPU=True,
        no_competing_GPU_work=True, unresolved_ownership=False, CPU_threads=24, worker_threads=4,
        checkpoint_identity=earned['checkpoint_identity'], boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        created_utc=datetime.now(timezone.utc).isoformat(), actual_owner_and_lease_snapshot=status,
        scope='Fresh availability; original exclusive leases required before child work')
    inputs = dict(schema='sft31_root_numerical_dispatch_inputs_v1', arm=name, refs=dict(
        root_source_review=ref(H/(P+'review-v1.json')),
        root_cost=ref(H/'sft31-placement-replay-numerical-root-resume-20261011-cost-v1.json'),
        current_authority=write(H/(P+'authority-'+name+'-v1.json'), authority)))
    input_path = H/(Q+'root-inputs-'+name+'-v1.json'); write(input_path, inputs)
    argv = prep['future_assembly_commands'][name]; assert argv[-1] == str(input_path)
    subprocess.run(argv, check=True, timeout=45)
    print(json.dumps(dict(arm=name, source_admission_complete=True, queue_dispatch=False,
        manifest=str(H/(Q+'queue-manifest-'+name+'-v1.json')))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('review', 'control', 'candidate'))
    action = parser.parse_args().action
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    path = H/(Q+'preparation-v1.json'); pinned = ref(path)
    assert pinned['sha256'] == 'c77c3fe5e6be862d781e4c6238f327910921c3ce8e28c74160ce1b0ae25a77b9'
    preparation = json.loads(path.read_bytes())
    if action == 'review': review(preparation, pinned)
    else: arm(preparation, action)
