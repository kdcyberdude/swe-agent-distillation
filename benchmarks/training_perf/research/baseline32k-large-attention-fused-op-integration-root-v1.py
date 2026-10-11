"""Root-only admission for retained historical attention inputs and FP32 reference."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
worker = __import__('baseline32k-large-attention-fused-op-integration-worker-v1')
original = __import__('baseline32k-large-SFT600-observer-root-v1')
PREFIX = 'baseline32k-large-attention-fused-op-integration-'


def admit():
    require, read, sha, write = worker.require, worker.read, worker.sha, worker.write
    review_path, manifest_path = [HERE/(PREFIX+n) for n in ('root-review-v1.json', 'manifest-v1.json')]
    require(all(not p.exists() for p in (worker.AP, review_path, manifest_path)), 'New one-time root outputs')
    plan = read(worker.PREP)
    worker.validate_plan(plan, dict(plan, default_off=False, dispatch_allowed=True,
        root_admission=dict(review={}, attempt_id='0'*32, admitted=True)))
    join = plan['original_capture_provenance']
    for item in (join['outer_receipt'], join['root_capture_review'], join['metadata']['global']):
        require(sha(item['path']) == item['sha256'], 'Unchanged actual historical capture provenance')
    receipt = read(join['outer_receipt']['path'])
    require(receipt['exit_code'] == 0 and receipt['finished_utc'], 'Actual closed successful original capture')
    failure = plan['old_FP32_reference_failure']
    report = read(failure['path'])
    require(sha(failure['path']) == failure['sha256'] and report['numerical_qualified'] is False
        and report['status'] == 'FAILED_BEFORE_NUMERICAL_QUALIFICATION', 'Historical failure remains unqualified')
    for path, digest in plan['source_proof'].items():
        proof = read(path)
        require(sha(path) == digest and proof['passed'] and proof['GPU_calls'] == 0
            and proof['framework_imports'] == 0, 'Actual CPU-only operation/interface proof')
        require(all(sha(p) == d for p, d in proof['source_sha256'].items()), 'Unchanged operation proof sources')
    native_review = read(original.NATIVE_REVIEW)
    require(sha(original.NATIVE_REVIEW) == '63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
        and native_review['passed'], 'Retained native source endpoints')
    additional = dict(native_review['additional_source_sha256'])
    additional.update({str(Path(__file__).resolve()): sha(__file__),
                       str(Path(original.__file__).resolve()): sha(original.__file__)})
    site = worker.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/safetensors'
    endpoints = [site/'__init__.py', site/'torch.py', *site.glob('_safetensors_rust*.so')]
    require(len(endpoints) == 3, 'Exact installed safe-tensor decoder endpoints')
    additional.update({str(path): sha(path) for path in endpoints})
    require(all(p not in plan['source_sha256'] or plan['source_sha256'][p] == d
        for p, d in additional.items()), 'No conflicting source identity')
    sources = {**plan['source_sha256'], **additional}
    require(all(sha(path) == digest for path, digest in sources.items()), 'Actual unchanged installed and operation sources')
    fixture = plan['fixture_manifest']
    require(sha(fixture['path']) == fixture['sha256'] and read(fixture['path']) == plan['fixture_metadata'],
        'Exact complete represented-input metadata')
    for path, digest in plan['fixture_payload_sha256'].items():
        require(worker.stable_stat(Path(path)) == plan['fixture_stable_stat'][path]
            and sha(path) == digest and worker.stable_stat(Path(path)) == plan['fixture_stable_stat'][path],
            'Independently streamed unchanged input and FP32 reference')
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        require(len(descriptors) == 7 and not list((DEFAULT_QUEUE/'ready').glob('*.json')), 'Original all-six lease gate')
        owners, queue = sample(LAB), read(DEFAULT_QUEUE/'status.json')
        require(not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
            and not owners['active_lab_jobs'] and set(owners['gpus']) == set(range(6))
            and all(owners['gpus'][i]['uuid'] == plan['GPU_UUIDs'][i]
                and all(row['type'] == 'G' for row in owners['gpus'][i]['owners']) for i in range(6)),
            'Actual owners and leases; idle owned cards remain unavailable')
        free = shutil.disk_usage(worker.ROOT).free
        require(free >= 8*2**30+worker.EXECUTION['output_reserve_bytes'], 'Bounded output plus eight GiB headroom')
        write(review_path, dict(source_review_passed=True, root_authorized_once=True, blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), additional_source_sha256=additional,
            reviewed_source_sha256=sources, current_owner_snapshot=owners, current_queue_snapshot=queue,
            capture_queue_receipt=join['outer_receipt'], old_FP32_reference_failure=failure,
            fixture_payloads_independently_streamed=True, fixture_payload_bytes=plan['payload_bytes'],
            disk_free_bytes=free, checkpoint_loaded=False,
            qualification_scope='Historical1924 whole-attention arithmetic only; no current32K speed, full model, quality or sustained MFU qualification.'))
        admitted = dict(plan, default_off=False, dispatch_allowed=True,
            root_admission=dict(review=original.link(review_path), attempt_id=uuid.uuid4().hex, admitted=True))
        worker.validate_plan(plan, admitted)
        worker.native.review_sources(admitted)
        write(worker.AP, admitted)
        manifest = dict(label=plan['job_label'], command=[str(worker.ROOT/'benchmarks/.venv/bin/python'),
            str(HERE/(PREFIX+'controller-v1.py')), '--run', '--output', '{output}'],
            gpus=list(range(6)), cpu_threads=4, worker_threads=1, max_ram_gib=8, timeout_seconds=120,
            max_gpu_memory_mib={str(i): 4096 if i == 2 else 64 for i in range(6)},
            environment=dict(CUBLAS_WORKSPACE_CONFIG=':4096:8'), kind='diagnostic', diagnostic_timing=True,
            root_authorized_once=True, dispatch_allowed=True, source_sha256=worker.queue_sources(admitted),
            decision=plan['decision'])
        validate(manifest)
        write(manifest_path, manifest)
        return original.link(manifest_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--admit', action='store_true')
    if parser.parse_args().admit:
        worker.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and os.sched_getaffinity(0) == {46},
                       'Root-only fresh CPU46 admission')
        print(json.dumps(admit()))
    else:
        print('{"default_off":true,"GPU_calls":0,"authority_calls":0,"fixture_payload_reads":0}')
