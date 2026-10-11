"""Fresh original all-six admission for the unchanged small SFT600 observer."""
import argparse
from datetime import datetime, timezone
import hashlib
import os
from pathlib import Path
import shutil
import sys
import uuid

worker = __import__('baseline32k-small-SFT600-observer-query600-worker-v1')
HERE, ROOT = worker.HERE, worker.ROOT
PREFIX = 'baseline32k-small-SFT600-observer-query600-'
REVIEW = HERE / (PREFIX + 'root-review-v1.json')
MANIFEST = HERE / (PREFIX + 'manifest-v1.json')
NATIVE_REVIEW = HERE / 'baseline32k-small-sft-pm-review-v3.json'
PINS = {
    'worker-v1.py': 'a5f153a31b518171303fdea00137427ea066e7e10749d3a32bf9327f0eebbb7a',
    'controller-v1.py': '493faa80e5970f2931a34dbee06b7a15c347cd79c664adcbed21ebf5708a3c40',
    'PREP-build-v1.py': '7b37664c1f81bb7f91a1d238598eba289e67ce8a2107e41f06192b7813c7588d',
    'CPUproof-v1.py': 'c3695ccd2d278d070caf65d140eef0eb2a4fa0ec7d5b4c0b01218a9304186b00',
    'PREP-v1.json': 'bd070b53067d13dd0455ae629c30d809fd711efdf1fb8269e8009620cf2179f7',
    'CPUproof-v1.json': '18edb9d3665d2ab250aaa46ecec64aa9d57d97088079c064b9d299587cedae22',
}


def model_witness(plan):
    witness = plan['actual_native600']
    worker.require(worker.sha(witness['path']) == witness['sha256'], 'Retained native600 witness')
    retained = worker.read(witness['path'])
    result = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / retained['label'] / 'worker/result.json'
    worker.require(worker.sha(result) == retained['evidence_sha256'][str(result)], 'Original native result join')
    native = worker.read(result)
    model = Path(native['model_path'])
    checkpoint = model / 'model.safetensors'
    def stat():
        value = checkpoint.stat()
        return dict(device=value.st_dev, inode=value.st_ino, size=value.st_size,
                    mtime_ns=value.st_mtime_ns, ctime_ns=value.st_ctime_ns)
    before = stat()
    with checkpoint.open('rb') as handle:
        length = int.from_bytes(handle.read(8), 'little')
        worker.require(0 < length <= 2**20, 'Bounded retained checkpoint header')
        header = handle.read(length)
    after = stat()
    started = int(datetime.fromisoformat(native['started_utc']).timestamp() * 1e9)
    revision = (model / '.cache/huggingface/download/model.safetensors.metadata').read_text().splitlines()[0]
    worker.require(before == after and before['size'] == native['checkpoint_bytes']
        and max(before['mtime_ns'], before['ctime_ns']) < started
        and len(header) == length and hashlib.sha256(header).hexdigest() == native['checkpoint_header_sha256']
        and worker.sha(model / 'config.json') == native['model_config_sha256']
        and revision == native['huggingface_revision'], 'Original model metadata and stable file identity')
    return dict(path=str(checkpoint), stable_stat=after, header_sha256=native['checkpoint_header_sha256'],
        config_sha256=native['model_config_sha256'], revision=revision, retained_result=str(result),
        scope='Original header/size/config/revision and unchanged file timestamps predating native baseline; full payload hash unknown.')


def admit():
    worker.require(all(not path.exists() for path in (worker.AP, REVIEW, MANIFEST)), 'New append-only admission outputs')
    for suffix, digest in PINS.items():
        worker.require(worker.sha(HERE / (PREFIX + suffix)) == digest, 'Frozen small600 packet: ' + suffix)
    plan = worker.read(worker.PREP)
    proof = worker.read(HERE / (PREFIX + 'CPUproof-v1.json'))
    worker.require(proof['passed'] and proof['GPU_calls'] == 0 and proof['framework_imports'] == 0
        and proof['AP_or_dispatch'] is False
        and all(worker.sha(path) == digest for path, digest in proof['source_sha256'].items()), 'Actual source-only proof')
    native_admission = worker.read(worker.origin.AP)['root_admission']['review']
    worker.require(Path(native_admission['path']) == NATIVE_REVIEW
        and worker.sha(NATIVE_REVIEW) == native_admission['sha256'], 'Original admitted native review identity')
    native_review = worker.read(NATIVE_REVIEW)
    worker.require(native_review['passed'], 'Retained native installed-source review')
    additional = dict(native_review['additional_source_sha256'])
    additional[str(Path(__file__).resolve())] = worker.sha(__file__)
    sources = {**plan['source_sha256'], **additional, str(worker.PREP): worker.sha(worker.PREP)}
    worker.require(all(name not in plan['source_sha256'] or plan['source_sha256'][name] == digest
        for name, digest in additional.items()) and all(worker.sha(path) == digest for path, digest in sources.items()),
        'Unchanged original local/installed source endpoints')
    worker.require(plan['cost'] == native_review['cost'] and plan['timeout_seconds'] == 850,
        'Original800/830 worker/controller,850 queue,26CPU128GiB and allocator caps')
    model = model_witness(plan)
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        owners, queue = sample(LAB), worker.read(DEFAULT_QUEUE / 'status.json')
        worker.require(len(descriptors) == 7 and not owners['active_lab_jobs'] and not queue['paused']
            and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
            and not list((DEFAULT_QUEUE / 'ready').glob('*.json')), 'Fresh original all6 leases and empty queue')
        worker.require(set(owners['gpus']) == set(range(6)) and all(
            owners['gpus'][rank]['uuid'] == plan['GPU_UUIDs'][rank]
            and all(row['type'] == 'G' for row in owners['gpus'][rank]['owners']) for rank in range(6)),
            'Actual original GPU identities and no compute owners; GPU6 excluded')
        free = shutil.disk_usage(ROOT).free
        budget = plan['budget_basis']
        worker.require(free >= sum(budget[key] for key in ('passive_output_reserve_bytes',
            'diagnostic_output_reserve_bytes', 'retained_disk_headroom_bytes')), 'Bounded output reserve plus8GiB headroom')
        worker.write(REVIEW, dict(source_review_passed=True, checked_at_UTC=datetime.now(timezone.utc).isoformat(),
            additional_source_sha256=additional, reviewed_source_sha256=sources,
            root_checked_metadata_sha256={str(NATIVE_REVIEW): worker.sha(NATIVE_REVIEW)},
            current_owner_snapshot=owners, current_queue_snapshot=queue, model_identity=model,
            actual_disk_free_bytes=free, resource_limit=budget, numerical_qualified=False,
            performance_overhead_qualified=False, ten_minute_target_qualified=False))
        admitted = dict(plan, default_off=False, dispatch_allowed=True,
            root_admission=dict(review=dict(path=str(REVIEW), sha256=worker.sha(REVIEW)), attempt_id=uuid.uuid4().hex, admitted=True))
        worker.guard.review_sources(admitted)
        worker.write(worker.AP, admitted)
        worker.admission(worker.AP)
        job = dict(label=plan['job_label'], command=[str(ROOT / 'benchmarks/.venv/bin/python'),
            str(HERE / (PREFIX + 'controller-v1.py')), '--run', '--output', '{output}'], gpus=list(range(6)),
            cpu_threads=26, worker_threads=4, max_ram_gib=128, timeout_seconds=850,
            max_gpu_memory_mib={str(rank): 31744 if rank in (0, 1, 5) else 24064 for rank in range(6)},
            environment={}, kind='diagnostic', diagnostic_timing=True, decision=budget['decision'],
            source_sha256=worker.queue_sources(admitted))
        validate(job)
        worker.write(MANIFEST, job)
        return dict(path=str(MANIFEST), sha256=worker.sha(MANIFEST))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46}, 'Root CPU46 only')
        print(worker.origin.json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"model_reads":0}')
