"""Review the copied warm-call correction and reuse the full-six admission gates."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H = Path('/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf/research')
P = 'sft31-placement-replay-numerical-endpoint-root-resume-20261011-'
Q = 'sft31-placement-replay-numerical-endpoint-recovery-resume-20261011-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def review(prep, prior):
    inherited = json.loads((H/'sft31-placement-replay-numerical-workspace-root-resume-20261011-review-v1.json').read_bytes())
    assert inherited['source_review_passed'] and not inherited['blockers']
    assert all(prep['source_sha256'][key] == value for key, value in inherited['reviewed_source_sha256'].items())
    assert len(prep['source_sha256']) == 692
    previous = json.loads(Path(prep['predecessor_dispatch_PREP']['path']).read_bytes())
    for key in ('cost', 'qualification', 'capture_contract', 'expected_counts', 'workspace_environment'):
        assert prep[key] == previous[key]
    worker = H/(Q+'worker-v1.py')
    assert prior.ref(worker)['sha256'] == '0978694a0eb7da62b97acec771347dafc85b36046d2954798b8b4f59ef99a359'
    binding = load(worker, '_root_reviewed_endpoint')
    assert len(binding._changes) == 4 and binding._inverse == binding._original
    assert "complete=complete.replace('return super().complete(0, row, {}, {})','return super().complete(0, row)',1)" in binding._after
    total = 0
    for name, digest in prep['source_sha256'].items():
        path = Path(name); before = path.stat()
        total += before.st_size; assert before.st_size <= 12*2**20 and total <= 64*2**20
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
        after = path.stat()
        identity = lambda st: (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
        assert identity(before) == identity(after), name
    fixture = load(H/(Q+'source-proof-v1.py'), '_root_actual_endpoint_fixture')
    # Reuse its bounded collaborators; execute actual native/control/placement method bodies.
    os.environ['LOCAL_RANK'] = '0'
    checks = fixture.check()
    result = dict(source_review_passed=True, blockers=[], all_qualification_held=True,
        reviewed_source_sha256=prep['source_sha256'], root_complete_source_rehash_passed=True,
        source_count=len(prep['source_sha256']), source_bytes=total,
        source_preparation=prior.ref(H/(Q+'preparation-v1.json')),
        root_executed_actual_MRO_fixture=checks,
        delta='Warm step delegates two arguments to the actual parent; productive body and capture/export unchanged',
        qualification='Source and RAM fixtures only; actual productive capture and numerical/quality/gain held',
        GPU_or_checkpoint_actions=0, utc=datetime.now(timezone.utc).isoformat())
    prior.write(H/(P+'review-v1.json'), result)
    print(json.dumps(dict(source_review_passed=True, source_count=len(prep['source_sha256']), source_bytes=total)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('action', choices=('review', 'control', 'candidate'))
    action = parser.parse_args().action
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    prior = load(H/'sft31-placement-replay-numerical-workspace-root-resume-20261011-admit-v1.py', '_root_original_full_six_admission')
    prior.P, prior.Q = P, Q
    path = H/(Q+'preparation-v1.json')
    assert prior.ref(path)['sha256'] == '557b8bce9db08c8cf4cf32363af3e8efa3a09833f98d3b491505e4e15052c335'
    preparation = json.loads(path.read_bytes())
    if action == 'review': review(preparation, prior)
    else: prior.arm(preparation, action)
