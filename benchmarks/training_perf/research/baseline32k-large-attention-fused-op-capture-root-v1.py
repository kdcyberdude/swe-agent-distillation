"""Root-only native admission for two actual attention contraction fixtures."""
import argparse
from datetime import datetime, timezone
import importlib.util
import os
from pathlib import Path
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent
PREFIX = 'baseline32k-large-attention-fused-op-capture-'


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def admit():
    worker = load(HERE / (PREFIX + 'worker-v1.py'), 'root_native_fixture_worker')
    original = load(HERE / 'baseline32k-large-SFT600-observer-root-v1.py', 'root_native_capacity_admission')
    require, read, sha, write = worker.require, worker.read, worker.sha, worker.write
    review_path = HERE / (PREFIX + 'root-review-v1.json')
    manifest_path = HERE / (PREFIX + 'manifest-v1.json')
    require(all(not p.exists() for p in (worker.AP, review_path, manifest_path)), 'New root outputs')
    require(sha(worker.PREP) == '24f95ce93da728329cf31f19dc2627c61ec851a2817795d22a5c872fdaa52699', 'Frozen capture PREP')
    plan = read(worker.PREP)
    for path, digest in plan['source_proof'].items():
        proof = read(path)
        require(sha(path) == digest and proof['passed'] and proof['GPU_calls'] == 0
                and proof['framework_imports'] == 0, 'Earned source-only capture proof')
    native_review, full = read(original.NATIVE_REVIEW), read(original.FULL_PROOF)
    require(sha(original.NATIVE_REVIEW) == '63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
            and sha(original.FULL_PROOF) == '83e5edcbd40cf4763caf944f3317d8ed86801c69c7c2b02ae4184bc96c8846e5'
            and native_review['passed'], 'Retained native closure and full-content proof')
    additional = dict(native_review['additional_source_sha256'])
    additional.update({str(Path(__file__).resolve()): sha(__file__),
                       str(Path(original.__file__).resolve()): sha(original.__file__)})
    require(all(p not in plan['source_sha256'] or plan['source_sha256'][p] == digest
                for p, digest in additional.items()), 'Native and capture source identities agree')
    for path, digest in {**plan['source_sha256'], **additional}.items():
        require(sha(path) == digest, 'Exact native source endpoint: ' + path)
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        require(len(descriptors) == 7 and not list((DEFAULT_QUEUE / 'ready').glob('*.json')), 'Original exclusive all6 admission')
        owners, queue = sample(LAB), read(DEFAULT_QUEUE / 'status.json')
        stat = Path(full['model_path']).stat()
        identity = dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
        boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
        free = shutil.disk_usage(worker.ROOT).free
        original.validate_current(plan, owners, queue, full, identity, boot, free)
        require(not queue['paused'] and free >= 2*2**30 + 2**30 + 8*2**30,
                'Dispatch active; passive output plus1GiB fixtures and8GiB headroom')
        write(review_path, dict(source_review_passed=True, root_authorized_once=True, blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), additional_source_sha256=additional,
            reviewed_source_sha256={**plan['source_sha256'], **additional}, current_owner_snapshot=owners,
            current_queue_snapshot=queue, actual_model_content=original.link(original.FULL_PROOF),
            retained_native_review=original.link(original.NATIVE_REVIEW),
            disk_reserve=dict(actual_free_bytes=free, passive_bytes=2*2**30, fixture_bytes=2**30, headroom_bytes=8*2**30),
            qualification_scope='Native warmup fixture capture then original reset/one real Adam/drains; no performance, numerical or600 promotion.'))
        admitted = dict(plan, default_off=False, dispatch_allowed=True,
            root_admission=dict(review=original.link(review_path), attempt_id=uuid.uuid4().hex, admitted=True))
        worker.validate_plan(plan, admitted)
        worker.native.review_sources(admitted)
        write(worker.AP, admitted)
        manifest = original.manifest(admitted)
        manifest.update(command=[str(worker.ROOT / 'benchmarks/.venv/bin/python'),
            str(HERE / (PREFIX + 'controller-v1.py')), '--run', '--output', '{output}'],
            source_sha256=worker.queue_sources(admitted), decision=plan['budget_basis']['decision'])
        validate(manifest)
        write(manifest_path, manifest)
        return original.link(manifest_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or os.sched_getaffinity(0) != {46}:
            raise ValueError('Explicit root-only CPU46 admission')
        import json
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"authority_calls":0,"GPU_calls":0}')
