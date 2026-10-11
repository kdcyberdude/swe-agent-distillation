"""Default-off root-only admission for the frozen native SFT observer screen."""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import resource
import shutil
import signal
import sys
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'baseline32k-large-SFT600-observer-'
REVIEW = HERE / (PREFIX + 'root-review-v1.json')
MANIFEST = HERE / (PREFIX + 'manifest-v1.json')
CPU_PROOF = HERE / (PREFIX + 'root-CPUproof-v1.json')
NATIVE_REVIEW = HERE / 'baseline32k-large-sft-sustained-review-v1.json'
FULL_PROOF = HERE / 'baseline32k-large-grpo-cycle-model-full-content-v1.json'
MODEL_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'
PASSIVE_RESERVE = 2 * 2**30
DIAGNOSTIC_RESERVE = 256 * 2**20
HEADROOM = 8 * 2**30
PINNED = {
    'worker-v1.py': 'b2c79947d10eb88b27db399d81a9ba2630f6b459afec107bf6fae8c373128134',
    'controller-v1.py': 'ac6ecb8971c0117d222dc8baaf1fce76fe5ce9bf79ee647fbf5d18876dd3b2d2',
    'PREP-build-v1.py': '1f033c60af3a8f9e152db867961ac0f76902fb53cef1f13ff778b1e0922f99b6',
    'CPUproof-v1.py': '74c77a5a88cda35084b3aa33a50d29fc76bb7efe2006cdea8b241d8d6f47ee6d',
    'PREP-v1.json': '84e3b2a4f2a7ecb0fba299764866b881948b68c0d84c7ec82c3523773ffdd8cf',
    'CPUproof-v1.json': '426df8bd7a61d5d15d9afe8a88429402b4e862d465363c0c695560f15e95f3c9',
}
spec = importlib.util.spec_from_file_location('root_frozen_native_SFT_observer', HERE / (PREFIX + 'worker-v1.py'))
worker = importlib.util.module_from_spec(spec); spec.loader.exec_module(worker)
require, read, sha = worker.require, worker.read, worker.sha


def link(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=sha(path))


def write(path, value):
    worker.write(path, value)
    return link(path)


def pinned_sources():
    result = {str(HERE / (PREFIX + name)): digest for name, digest in PINNED.items()}
    result[str(NATIVE_REVIEW)] = '63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
    result[str(FULL_PROOF)] = '83e5edcbd40cf4763caf944f3317d8ed86801c69c7c2b02ae4184bc96c8846e5'
    return result


def validate_current(plan, owners, queue, full, stat, boot, disk_free):
    require(plan['GPU_UUIDs'] == worker.native.read(worker.native.PREP)['GPU_UUIDs']
            and plan['cost']['worker_seconds'] == 580 and plan['cost']['controller_seconds'] == 590
            and plan['timeout_seconds'] == 600 and plan['cost']['cpu_threads'] == 26
            and plan['cost']['host_max_ram_gib'] == 128
            and plan['cost']['allocator_bytes'] == {str(rank): 23622320128 for rank in range(6)},
            'Frozen600/590/580 all6 native26CPU128GiB22GiB screen')
    require(not owners['active_lab_jobs'] and set(owners['gpus']) == set(range(6))
            and all(owners['gpus'][rank]['uuid'] == plan['GPU_UUIDs'][rank]
                    and all(row['type'] == 'G' for row in owners['gpus'][rank]['owners']) for rank in range(6)),
            'Actual all6 canonical identities and absence of compute/lab owners')
    require(not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'],
            'No current queued/running/orphaned allocation')
    require(Path(plan['checkpoint_identity']['path']).resolve() == Path(full['model_path']).resolve()
            and full['status'] == 'pass' and full['stable_identity'] is True
            and full['original_full_hash_matches'] is True and full['sha256'] == MODEL_SHA
            and full['boot_id'] == boot and full['after_stat'] == stat
            and stat['size'] == plan['checkpoint_identity']['bytes'] == 23265352448,
            'Retained original full checkpoint proof belongs to unchanged current path/stat/boot')
    require(disk_free >= PASSIVE_RESERVE + DIAGNOSTIC_RESERVE + HEADROOM,
            'Bounded passive/diagnostic output reserve plus8GiB retained headroom')


def manifest(plan):
    return dict(label=plan['job_label'], command=[str(ROOT / 'benchmarks/.venv/bin/python'),
        str(HERE / (PREFIX + 'controller-v1.py')), '--run', '--output', '{output}'],
        gpus=list(range(6)), cpu_threads=26, worker_threads=4, max_ram_gib=128, timeout_seconds=600,
        max_gpu_memory_mib={str(rank): 31744 if rank in (0, 1, 5) else 24064 for rank in range(6)},
        environment={}, kind='diagnostic', diagnostic_timing=True, root_authorized_once=True,
        dispatch_allowed=True,
        decision='Original native warmup plus one real measured SFT Adam update: verify observer ingress and complete F/B/head capture within capacity budget; no600/performance/quality qualification.')


def admit():
    require(all(not path.exists() for path in (worker.AP, REVIEW, MANIFEST)), 'New append-only root admission outputs')
    frozen = pinned_sources()
    for name, digest in frozen.items():
        require(sha(name) == digest, 'Frozen proposal/prerequisite changed: ' + name)
    proof = read(CPU_PROOF)
    require(proof['passed'] is True and proof['AP_or_dispatch'] is False,
            'Held source-only root admission proof')
    for name, digest in proof['source_sha256'].items():
        require(sha(name) == digest, 'Root helper/proof source changed: ' + name)
    require(proof['source_sha256'].get(str(Path(__file__).resolve())) == sha(__file__)
            and all(proof['source_sha256'].get(name) == digest for name, digest in frozen.items()),
            'Exact root helper and six frozen proposal proof pins')
    plan = read(worker.PREP)
    native_review, full = read(NATIVE_REVIEW), read(FULL_PROOF)
    require(native_review['passed'] is True, 'Retained native installed-source review')
    additional = dict(native_review['additional_source_sha256'])
    additional.update({str(Path(__file__).resolve()): sha(__file__),
        str(HERE / (PREFIX + 'root-CPUproof-v1.py')): sha(HERE / (PREFIX + 'root-CPUproof-v1.py'))})
    sources = {**plan['source_sha256'], **additional, **frozen, str(CPU_PROOF): sha(CPU_PROOF)}
    require(all(name not in plan['source_sha256'] or plan['source_sha256'][name] == digest
                for name, digest in additional.items()), 'Native installed/PREP source identities agree')
    for name, digest in sources.items():
        require(sha(name) == digest, 'Native source/input endpoint changed: ' + name)
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        require(len(descriptors) == 7, 'Existing lab SH/all6 UUID EX lease absence gate')
        owners, queue = sample(LAB), read(DEFAULT_QUEUE / 'status.json')
        require(not list((DEFAULT_QUEUE / 'ready').glob('*.json')), 'No prepared queue work awaiting dispatch')
        model_stat = Path(full['model_path']).stat()
        stat = dict(device=model_stat.st_dev, inode=model_stat.st_ino, size=model_stat.st_size,
                    mtime_ns=model_stat.st_mtime_ns, ctime_ns=model_stat.st_ctime_ns)
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        free = shutil.disk_usage(ROOT).free
        validate_current(plan, owners, queue, full, stat, boot, free)
        review = write(REVIEW, dict(schema='baseline32k_large_SFT600_observer_capacity_root_review_v1',
            source_review_passed=True, root_authorized_once=True, blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), boot_id=boot,
            additional_source_sha256=additional, reviewed_source_sha256=sources,
            retained_native_review=link(NATIVE_REVIEW), actual_model_content=link(FULL_PROOF),
            source_only_CPU_proof=link(CPU_PROOF), current_owner_snapshot=owners, current_queue_snapshot=queue,
            lease_absence='Existing gpu_queue.reservation: lab SH + six sorted UUID EX locks held during admission',
            resource_limit=dict(GPUs=list(range(6)), CPU_threads=26, RAM_GiB=128,
                worker_seconds=580, controller_seconds=590, queue_seconds=600),
            disk_reserve=dict(actual_free_bytes=free, passive_bytes=PASSIVE_RESERVE,
                diagnostic_bytes=DIAGNOSTIC_RESERVE, retained_headroom_bytes=HEADROOM),
            observer_stage=worker.STAGE, numerical_qualified=False, performance_overhead_qualified=False,
            ten_minute_qualified=False))
        admitted = dict(plan, default_off=False, dispatch_allowed=True,
            root_admission=dict(review=review, attempt_id=uuid.uuid4().hex, admitted=True))
        worker.validate_plan(plan, admitted)
        worker.native.review_sources(admitted)
        write(worker.AP, admitted)
        job = manifest(admitted)
        job['source_sha256'] = worker.queue_sources(admitted)
        validate(job)
        return write(MANIFEST, job)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    args = parser.parse_args()
    if not args.admit:
        print('{"default_off":true,"authority_calls":0,"GPU_framework_calls":0}')
        return
    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
            'Root-only bounded CPU46 fresh admission ingress')
    resource.setrlimit(resource.RLIMIT_AS, (512 * 2**20, 512 * 2**20)); signal.alarm(120)
    print(json.dumps(admit()))


if __name__ == '__main__':
    main()
