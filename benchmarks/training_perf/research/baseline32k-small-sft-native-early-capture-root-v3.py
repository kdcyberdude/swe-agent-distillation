"""Fresh root admission for one original native forward/backward capture."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import uuid
from datetime import datetime, timezone

worker = __import__('baseline32k-small-sft-native-early-capture-worker-v3')
sys.path.insert(0, str(worker.HERE.parent))
from gpu_queue import LAB, UUIDS, sample


def admit():
    assert os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    began = time.monotonic()
    w = worker
    assert w.sha(w.PREP) == 'de7c8d13e95e812148af19533391fe1d6a206d3ed5b8510f23d900e1c347f799'
    prep = w.read(w.PREP)
    prior = w.read(w.HERE/'baseline32k-small-sft-fa4-local32k-root-review-v1.json')
    additional = dict(prior['additional_source_sha256'])
    additional[str(Path(__file__).resolve())] = w.sha(Path(__file__))
    sources = dict(prep['source_sha256'])
    for name, digest in additional.items():
        assert name not in sources or sources[name] == digest
        sources[name] = digest
    total = 0
    for name, digest in sources.items():
        raw = Path(name).read_bytes()
        total += len(raw)
        assert total <= 64*2**20 and hashlib.sha256(raw).hexdigest() == digest, name
    assert w.sha(prep['inputs']) == prep['inputs_sha256']
    proof_path = w.HERE/(w.PREFIX+'CPUproof-v3.json')
    proof = w.read(proof_path)
    assert proof['passed'] and proof['framework_imports'] == proof['GPU_calls'] == proof['tensor_payload_reads'] == 0
    queue = w.read(w.ROOT/'benchmarks/results/training_perf/gpu_queue/status.json')
    assert not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    owners = sample(LAB)
    assert not owners['active_lab_jobs']
    assert all(x['type'] == 'G' for g in owners['gpus'].values() for x in g['owners'])
    locks = []
    try:
        for path in [LAB/'lease.lock', *[LAB/'gpu-leases'/(u+'.lock') for u in sorted(UUIDS)]]:
            stream = path.open('r')
            fcntl.flock(stream, fcntl.LOCK_EX|fcntl.LOCK_NB)
            locks.append(stream)
    finally:
        for stream in reversed(locks):
            stream.close()
    assert len(locks) == 7
    free = shutil.disk_usage(w.ROOT).free
    assert free >= prep['cost']['owned_output_max_bytes'] + prep['cost']['disk_headroom_bytes']
    memory = int(next(row.split()[1] for row in Path('/proc/meminfo').read_text().splitlines()
                      if row.startswith('MemAvailable:')))*1024
    assert memory >= 128*2**30
    review = dict(source_review_passed=True, root_authorized_once=True, blockers=[],
        checked_at_UTC=datetime.now(timezone.utc).isoformat(), additional_source_sha256=additional,
        checked_source_pins=len(sources), checked_bytes=total, CPU_seconds=time.monotonic()-began,
        free_disk_bytes=free, host_available_RAM_bytes=memory, queue_snapshot=queue,
        fresh_owner_snapshot=owners, all7_locks_available=[str(f.name) for f in locks],
        current_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        input_sha256=prep['inputs_sha256'], source_proof=dict(path=str(proof_path), sha256=w.sha(proof_path)),
        decision=prep['decision'], limits=prep['cost'],
        source_review='Original native math; observed mask and operands, all-rank preclip stop. No model identity, numerical, quality, timing or first-divergence claim from this admission.')
    review_path = w.HERE/(w.PREFIX+'root-admission-review-v3.json')
    w.write(review_path, review)
    plan = copy.deepcopy(prep)
    plan.update(default_off=False, dispatch_allowed=True, root_admission=dict(
        review=dict(path=str(review_path), sha256=w.sha(review_path)), admitted=True, attempt_id=uuid.uuid4().hex))
    w.validate_plan(prep, plan)
    w.write(w.AP, plan)
    assert w.admission(w.AP) == plan
    manifest = dict(label=plan['job_label'], kind='diagnostic',
        command=[str(w.ROOT/'benchmarks/.venv/bin/python'), str(w.HERE/(w.PREFIX+'controller-v3.py')),
                 '--run', '--output', '{output}'],
        gpus=list(range(6)), cpu_threads=26, worker_threads=1, max_ram_gib=128, timeout_seconds=120,
        max_gpu_memory_mib={k:v//2**20 for k,v in plan['cost']['allocator_bytes'].items()},
        source_sha256=w.queue_sources(plan), environment=plan['required_launch_environment'], decision=plan['decision'])
    path = w.HERE/(w.PREFIX+'manifest-v3.json')
    w.write(path, manifest)
    return dict(admitted=True, manifest=str(path), source_pins=len(manifest['source_sha256']),
                free_disk_bytes=free, seconds=time.monotonic()-began, GPU_calls=0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--admit', action='store_true')
    print(json.dumps(admit() if parser.parse_args().admit else dict(default_off=True, GPU_calls=0)))
