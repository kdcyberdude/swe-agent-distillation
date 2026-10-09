"""Root admission of the frozen original-capacity TRAIN7 suffix."""
import hashlib
import json
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREFIX = 'grpo31-TRAIN7-epoch2-action-journal-retry-resume-20261009-'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')


def main():
    resource.setrlimit(resource.RLIMIT_AS, (3 * 2**30, 3 * 2**30))
    began = time.monotonic()
    prep_path = H / (PREFIX + 'preparation-v5.json')
    mf_path = H / (PREFIX + 'manifest-preparation-v5.json')
    guide_path = H / (PREFIX + 'root-admission-guide-v5-exact-current-capacity-final.json')
    proof_path = H / (PREFIX + 'actual-MF-admission-source-proof-v5.json')
    prep = json.loads(prep_path.read_text())
    mf = json.loads(mf_path.read_text())
    guide = json.loads(guide_path.read_text())
    assert sha(prep_path) == guide['GPU_preparation']['sha256']
    assert sha(mf_path) == guide['GPU_manifest_preparation']['sha256']
    assert sha(proof_path) == guide['actual_MF_contract_proof']['sha256']
    pins = dict(prep['source_sha256'])
    for path, digest in pins.items():
        assert sha(path) == digest, path
    free = shutil.disk_usage(ROOT).free
    assert free >= 71 * 2**30, '66 GiB service reservation plus 5 GiB independent work'
    review_path = H / (PREFIX + 'root-review-v5.json')
    review = {
        'reviewed_UTC': datetime.now(timezone.utc).isoformat(),
        'preparation': {'path': str(prep_path), 'sha256': sha(prep_path)},
        'manifest_preparation': {'path': str(mf_path), 'sha256': sha(mf_path)},
        'guide': {'path': str(guide_path), 'sha256': sha(guide_path)},
        'decision': 'Run the exact original 32760-input/8-output capacity and pending TRAIN7 seeds2–5. Preserve all objectives, lifetimes and original quality gates.',
        'source_count': len(pins), 'source_hashes_verified': True,
        'queue_owner_snapshot_UTC': '2026-10-09T05:26:10.628871+00:00',
        'GPUs': [2, 3, 4, 5], 'GPU6_excluded': True,
        'CPU_threads': 21, 'RAM_GiB': 144, 'queue_seconds': 3600,
        'live_free_disk_bytes': free, 'service_disk_reservation_bytes': 66 * 2**30,
        'independent_work_disk_reserve_bytes': 5 * 2**30,
        'whole_artifact_highwater_postrun_required': True,
        'actual_queue_lease_and_owner_gate_required': True,
        'controlled_performance_or_quality_promotion': False,
        'seconds': time.monotonic() - began,
    }
    write(review_path, review)
    for path in (prep_path, review_path, guide_path, proof_path):
        pins[str(path)] = sha(path)
    ap_path = Path(guide['exact_GPU_admitted_path'])
    admitted = {**prep, 'default_off': False, 'dispatch_admitted': True,
        'source_sha256': pins,
        'root_source_admission': {'path': str(review_path), 'sha256': sha(review_path)}}
    assert 'dispatch_allowed' not in admitted
    write(ap_path, admitted)
    mf.update(default_off=False, dispatch_admitted=True, dispatch_allowed=True,
        source_sha256={**pins, str(ap_path): sha(ap_path)})
    assert mf['root_authorized_once'] is True
    actual_mf = Path(guide['exact_GPU_manifest_path'])
    write(actual_mf, mf)
    sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
    import gpu_queue
    gpu_queue.validate(mf, verify_sources=True)
    print(json.dumps({'manifest': str(actual_mf), 'all_source_hashes_verified': True,
        'source_count': len(mf['source_sha256']), 'seconds': time.monotonic() - began,
        'live_free_disk_GiB': free / 2**30}))


if __name__ == '__main__':
    main()
