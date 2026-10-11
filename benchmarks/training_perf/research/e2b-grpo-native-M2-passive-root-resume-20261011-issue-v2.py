"""Issue fresh ownership evidence for the original native eager M2 actor screen."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'e2b-grpo-native-M2-passive-'+os.sys.argv[1]+'-root-resume-20261011-'
SCHEDULE = os.sys.argv[1]
assert SCHEDULE in ('serial','concurrent')
REVIEW = 'e2b-grpo-native-M2-passive-review-resume-20261011-'
Q = 'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def write(path, value):
    with path.open('x') as handle: json.dump(value, handle, indent=2); handle.write('\n')
    path.chmod(0o444)
    return ref(path)


def main():
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    preparation_path = H/(Q+'preparation-v2.json')
    assert ref(preparation_path)['sha256'] == '26f405797e41307309d12452ccc562eefef50b7c4366ef6943249bd5dc470538'
    preparation = json.loads(preparation_path.read_bytes())
    review_ref = ref(H/(REVIEW+'assembly-review-v1.json'))
    review = json.loads(Path(review_ref['path']).read_bytes())
    assert review['source_review_passed'] and not review['blockers']
    assert review['reviewed_source_sha256'] == preparation['source_sha256']
    owner_path = H/'e2b_owner_snapshot_v2.py'
    assert ref(owner_path)['sha256'] == preparation['source_sha256'][str(owner_path)]
    import sys
    sys.path.insert(0, str(H))
    spec = importlib.util.spec_from_file_location('_root_B1_current_owners', owner_path)
    owners = importlib.util.module_from_spec(spec); spec.loader.exec_module(owners)
    status = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT/'benchmarks/training_perf/gpu_queue.py'), 'status']))
    assert status['availability'] == {str(i): ['free', False] for i in range(6)}
    assert not status['running'] and not status['pending'] and not status['orphaned_jobs'] and not status['paused']
    assert status['sensing_error'] is None
    compute, live = owners.compute_snapshot(), owners.sample(owners.LAB)
    external = live['gpus'][0]['owners']; uuid = status['gpus']['0']['uuid']
    assert uuid == 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'
    assert all(row['pid'] == 5383 and row['type'] == 'G' for row in external)
    assert not any(row['uuid'] == uuid or row['pid'] == 5383 for row in compute['rows'])
    allowed = [dict(gpu=0, pid=row['pid'], type='G', identity=owners.process_identity(row['pid']), compute_uuids=[]) for row in external]
    with socket.socket() as sock: sock.bind(('127.0.0.1', 18080))
    dispatch = json.loads((H/'e2b-grpo-private-expand-root-assembly-resume-20261011-root-fresh-dispatch-v1.json').read_bytes())
    dispatch.update(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), observed_monotonic_ns=time.monotonic_ns(),
        queue_snapshot=status, allowed_external_owners=allowed, compute_snapshot=compute,
        owner_snapshot=dict(gpus=[dict(index=0, uuid=uuid, owners=[dict(pid=row['pid'], type='G') for row in external])]),
        process_identities={str(row['pid']): row['identity'] for row in allowed}, disk_headroom_bytes=shutil.disk_usage(ROOT).free)
    # Pure assembly checks these current stats against earned same-boot full identities.
    identity = json.loads(Path(dispatch['identity_receipt']['path']).read_bytes())
    def stat(path):
        value = Path(path).stat(); return [value.st_dev, value.st_ino, value.st_size, value.st_mtime_ns]
    assert stat(identity['model']['path']) == dispatch['model_stat'] == identity['model']['stat']
    assert stat(identity['adapter']['path']) == dispatch['adapter_stat'] == identity['adapter']['stat']
    assert stat(dispatch['interpreter']['path']) == dispatch['interpreter']['stat']
    cost_ref = ref(H/(P+'cost-v1.json'))
    dispatch['evidence_refs'] = dict(current_B1_source_review=review_ref, current_B1_root_cost=cost_ref)
    prerequisite = ref(H/'e2b-grpo-native-M2-readout-resume-20261011-qualification-v1.json')
    assert prerequisite['sha256'] == 'da3b1dea09080be6650c9cb3eabcac0875f4be57e7aa44877b478b9fbf74d4ec'
    dispatch.update(diagnostic_prerequisite=prerequisite, request_schedule=SCHEDULE)
    dispatch_ref = write(H/(P+'dispatch-v1.json'), dispatch)
    decision = dict(schema='e2b_native_M2_passive_root_assembly_decision_v1', root_authorized_once=True,
        assembly_script=ref(H/(Q+'assemble-v2.py')), source_preparation=ref(preparation_path),
        independent_actor_review=ref(H/(REVIEW+'actor-review-v1.json')),
        outputs={key:str(H/(P+suffix)) for key,suffix in
            [('packet','packet-v2.json'),('authority','authority-v2.json'),('plan','plan-v2.json'),('manifest','manifest-v2.json'),('result','result-v2.json')]})
    decision.update(cost=cost_ref, fresh_dispatch=dispatch_ref, independent_assembly_review=review_ref, diagnostic_prerequisite=prerequisite, request_schedule=SCHEDULE)
    decision_ref = write(H/(P+'decision-v1.json'), decision)
    argv = ['/usr/bin/python3', str(H/(Q+'assemble-v2.py')), '--assemble', '--decision', decision_ref['path'], '--decision-sha', decision_ref['sha256'], '--cost', cost_ref['path'], '--cost-sha', cost_ref['sha256'], '--dispatch', dispatch_ref['path'], '--dispatch-sha', dispatch_ref['sha256']]
    for key, value in [('decision', decision_ref), ('cost', cost_ref), ('dispatch', dispatch_ref)]:
        assert argv[argv.index('--'+key)+1] == value['path']
        argv[argv.index('--'+key+'-sha')+1] = value['sha256']
    subprocess.run(argv, check=True, timeout=120)
    print(json.dumps(dict(current_source_and_owner_admission_complete=True, queue_dispatch=False,
        manifest=str(H/(P+'manifest-v2.json')))))


if __name__ == '__main__': main()
