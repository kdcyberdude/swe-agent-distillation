"""Fresh all-six admission for one real 32K fusion pilot with retained controls."""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import shutil
import sys
import uuid

old = __import__('baseline32k-large-SFT600-observer-root-v1')
worker = __import__('baseline32k-large-SFT-fusedKV-pilot-worker-v1')
controller = __import__('baseline32k-large-SFT-fusedKV-pilot-controller-v1')
HERE, ROOT, PREFIX = worker.HERE, worker.ROOT, worker.PREFIX
REVIEW, MANIFEST = (HERE/(PREFIX+name+'-v1.json') for name in ('root-review','manifest'))
PINS = {
    'worker-v1.py': 'c6a42309c0d2b640a881ac77f1145b134461b3c64e626a2a08594df5a65eac26',
    'controller-v1.py': '487d6b035d186cba44ec2ed74cbcc3f03930ef0c992597d32f47b81ee22cb2fb',
    'PREP-build-v1.py': '330569259c379c18615c8221f65c13e6ae23f4dc9a085200e79233549e279f90',
    'CPUproof-v1.py': '31e473b1aa63e2a0e958edca29c601435e7f3eea400772c634d5b8dd649a6e78',
    'PREP-v1.json': '54707a34ca6b301058812dfeaf397332fef0dd806a98f5a9476d40a65a06bd0d',
    'CPUproof-v1.json': 'c4744cef0a1d76a3bb6d551a15084df190be3d742a17c964024a1bc476f158c8',
}


def admit():
    worker.require(all(not path.exists() for path in (worker.AP, REVIEW, MANIFEST)), 'New append-only pilot admission')
    for suffix, digest in PINS.items():
        worker.require(worker.sha(HERE/(PREFIX+suffix)) == digest, 'Frozen pilot proposal: '+suffix)
    plan = worker.read(worker.PREP)
    proof_path = HERE/(PREFIX+'CPUproof-v1.json')
    proof = worker.read(proof_path)
    worker.require(proof['passed'] and proof['GPU_calls'] == 0 and proof['framework_imports'] == 0
        and proof['AP_or_dispatch'] is False
        and all(worker.sha(path) == digest for path, digest in proof['source_sha256'].items()), 'Actual source-only pilot proof')
    worker.validate_plan(plan, dict(plan, default_off=False, dispatch_allowed=True,
        root_admission=dict(review={}, attempt_id='0'*32, admitted=True)))
    worker.require(plan['comparison_policy'] == controller.POLICY
        and controller.stat(plan['baseline']['state_path']) == plan['baseline']['state_stat'],
        'Declared first-step bounds and unchanged earned native state identity')
    worker.require(worker.sha(old.NATIVE_REVIEW) == '63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
        and worker.sha(old.FULL_PROOF) == '83e5edcbd40cf4763caf944f3317d8ed86801c69c7c2b02ae4184bc96c8846e5',
        'Retained original source and full-model content proof')
    native_review, full = worker.read(old.NATIVE_REVIEW), worker.read(old.FULL_PROOF)
    worker.require(native_review['passed'], 'Original installed-source review passed')
    additional = dict(native_review['additional_source_sha256'])
    additional.update({str(Path(__file__).resolve()): worker.sha(__file__), str(Path(old.__file__).resolve()): worker.sha(old.__file__)})
    sources = {**plan['source_sha256'], **additional, str(worker.PREP): worker.sha(worker.PREP), str(proof_path): worker.sha(proof_path)}
    worker.require(all(path not in plan['source_sha256'] or plan['source_sha256'][path] == digest
        for path, digest in additional.items()) and all(worker.sha(path) == digest for path, digest in sources.items()),
        'Unchanged executable/helper/input/control closure')
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        owners, queue = sample(LAB), worker.read(DEFAULT_QUEUE/'status.json')
        worker.require(len(descriptors) == 7 and not queue['paused'] and not list((DEFAULT_QUEUE/'ready').glob('*.json')),
            'Fresh original all-six leases and active empty ready queue')
        value = Path(full['model_path']).stat()
        stat = dict(device=value.st_dev, inode=value.st_ino, size=value.st_size,
                    mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns)
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        free = shutil.disk_usage(ROOT).free
        old.validate_current(plan, owners, queue, full, stat, boot, free)
        worker.require(free >= 2*2**30 + plan['cost']['diagnostic_output_reserve_bytes'] + 8*2**30,
            'Six real state exports plus passive counters and8GiB retained headroom')
        worker.write(REVIEW, dict(source_review_passed=True, root_authorized_once=True,
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), boot_id=boot,
            additional_source_sha256=additional, reviewed_source_sha256=sources,
            root_checked_metadata_sha256={str(old.NATIVE_REVIEW): worker.sha(old.NATIVE_REVIEW), str(old.FULL_PROOF): worker.sha(old.FULL_PROOF)},
            actual_model_content=old.link(old.FULL_PROOF), source_only_CPU_proof=old.link(proof_path),
            current_owner_snapshot=owners, current_queue_snapshot=queue, actual_disk_free_bytes=free,
            resource_limit=plan['cost'], original_native_state=plan['baseline'],
            numerical_qualified=False, training_quality_qualified=False, performance_gain_qualified=False))
        admitted = dict(plan, default_off=False, dispatch_allowed=True,
            root_admission=dict(review=old.link(REVIEW), attempt_id=uuid.uuid4().hex, admitted=True))
        worker.validate_plan(plan, admitted)
        worker.namespace['review_sources'](admitted)
        worker.write(worker.AP, admitted)
        job = old.manifest(admitted)
        job.update(command=[str(ROOT/'benchmarks/.venv/bin/python'), str(HERE/(PREFIX+'controller-v1.py')),
            '--run', '--output', '{output}'], decision=plan['budget_basis']['decision'], source_sha256=worker.queue_sources(admitted))
        validate(job)
        worker.write(MANIFEST, job)
        return old.link(MANIFEST)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root CPU46 only')
        print(worker.old.json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"model_or_state_reads":0}')
