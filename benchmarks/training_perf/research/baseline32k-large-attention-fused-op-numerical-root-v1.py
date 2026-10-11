"""Fresh root-only queue admission for two earned native dK/dV fixtures."""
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
worker = __import__('baseline32k-large-attention-fused-op-numerical-worker-v1')
original = __import__('baseline32k-large-SFT600-observer-root-v1')
PREFIX = 'baseline32k-large-attention-fused-op-numerical-'
CAPTURE = worker.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-large-attention-fused-op-capture-v1'


def admit():
    require, read, sha, write = worker.require, worker.read, worker.sha, worker.write
    review_path, manifest_path = [HERE/(PREFIX+n) for n in ('root-review-v1.json', 'manifest-v1.json')]
    require(all(not p.exists() for p in (worker.AP, review_path, manifest_path)), 'New root outputs')
    plan = read(worker.PREP)
    worker.validate_plan(plan, dict(plan, default_off=False, dispatch_allowed=True,
        root_admission=dict(review={}, attempt_id='0'*32, admitted=True)))
    receipt = read(CAPTURE/'receipt.json')
    capture_readout_path = HERE/'baseline32k-large-attention-fused-op-capture-readout-v1.json'
    capture_readout = read(capture_readout_path)
    require(receipt['exit_code'] == capture_readout['actual_outer_exit_code'] == 1 and receipt['finished_utc']
            and capture_readout['passed'] is True and capture_readout['failed_observer'] == 0
            and capture_readout['native_all6_cleanup_complete'] is True
            and capture_readout['fixture_provenance_qualified'] is True
            and plan['source_sha256'][str(capture_readout_path)] == sha(capture_readout_path)
            and capture_readout['actual_fixture_manifest'] == plan['fixture_manifest'],
            'Closed failed PM0 observer; independently earned all6 native cleanup and fixture provenance')
    require(Path(plan['fixture_manifest']['path']) == CAPTURE/'worker/rank2.attention-fixtures/manifest.json',
            'Exact earned capture fixture path')
    for path, digest in plan['source_proof'].items():
        proof = read(path)
        require(sha(path) == digest and proof['passed'] and proof['GPU_calls'] == 0
                and proof['framework_imports'] == 0, 'Actual source-only numerical interface proof')
        require(all(sha(p) == d for p, d in proof['source_sha256'].items()), 'Unchanged interface proof sources')
    native_review, full = read(original.NATIVE_REVIEW), read(original.FULL_PROOF)
    require(sha(original.NATIVE_REVIEW) == '63f47b81c795d14c3365a5cf560721615d5b080c53037b13773e68bfcf856936'
            and sha(original.FULL_PROOF) == '83e5edcbd40cf4763caf944f3317d8ed86801c69c7c2b02ae4184bc96c8846e5'
            and native_review['passed'], 'Retained native closure and full model proof')
    additional = dict(native_review['additional_source_sha256'])
    additional.update({str(Path(__file__).resolve()): sha(__file__),
                       str(Path(original.__file__).resolve()): sha(original.__file__)})
    require(all(p not in plan['source_sha256'] or plan['source_sha256'][p] == d
                for p, d in additional.items()), 'No conflicting native source identity')
    for path, digest in {**plan['source_sha256'], **additional}.items():
        require(sha(path) == digest, 'Unchanged actual fixture/source endpoint: '+path)
    fixture = read(plan['fixture_manifest']['path'])
    require(sha(plan['fixture_manifest']['path']) == plan['fixture_manifest']['sha256']
            and fixture['records'] == plan['fixture_records']
            and fixture['checkpoint_identity'] == plan['checkpoint_identity']
            and fixture['root_attempt'] == plan['capture_root_admission']['attempt_id'], 'Actual capture identity')
    for path, digest in plan['fixture_payload_sha256'].items():
        require(worker.stable_stat(Path(path)) == plan['fixture_stable_stat'][path]
                and sha(path) == digest and worker.stable_stat(Path(path)) == plan['fixture_stable_stat'][path],
                'Root independently streamed each unchanged real BF16 operand')
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, DEFAULT_QUEUE, reservation, sample, validate
    with reservation(LAB, list(range(6))) as descriptors:
        require(len(descriptors) == 7 and not list((DEFAULT_QUEUE/'ready').glob('*.json')), 'Original all6 lease gate')
        owners, queue = sample(LAB), read(DEFAULT_QUEUE/'status.json')
        require(not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
                and not owners['active_lab_jobs'] and set(owners['gpus']) == set(range(6))
                and all(owners['gpus'][i]['uuid'] == plan['GPU_UUIDs'][i]
                    and all(row['type'] == 'G' for row in owners['gpus'][i]['owners']) for i in range(6)),
                'Actual owner/queue absence; no borrowed or idle leased cards')
        stat = Path(full['model_path']).stat()
        identity = dict(device=stat.st_dev, inode=stat.st_ino, size=stat.st_size,
                        mtime_ns=stat.st_mtime_ns, ctime_ns=stat.st_ctime_ns)
        require(full['stable_identity'] and full['original_full_hash_matches'] and full['status'] == 'pass'
                and full['sha256'] == original.MODEL_SHA and full['after_stat'] == identity
                and full['boot_id'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip()
                and Path(plan['checkpoint_identity']['path']).resolve() == Path(full['model_path']).resolve(),
                'Current unchanged represented checkpoint with retained full hash')
        free = shutil.disk_usage(worker.ROOT).free
        require(free >= 8*2**30 + worker.EXECUTION['output_reserve_bytes'], 'Bounded output plus8GiB headroom')
        write(review_path, dict(source_review_passed=True, root_authorized_once=True, blockers=[],
            checked_at_UTC=datetime.now(timezone.utc).isoformat(), additional_source_sha256=additional,
            reviewed_source_sha256={**plan['source_sha256'], **additional}, current_owner_snapshot=owners,
            current_queue_snapshot=queue, capture_queue_receipt=original.link(CAPTURE/'receipt.json'),
            capture_failed_observer_readout=original.link(capture_readout_path),
            fixture_payloads_independently_streamed=True, fixture_payload_bytes=plan['payload_bytes'],
            actual_model_content=original.link(original.FULL_PROOF), disk_free_bytes=free,
            qualification_scope='Actual full/tail changed contraction only; no whole-model, training-quality or600 qualification.'))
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
            decision=plan['cost']['decision'])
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
