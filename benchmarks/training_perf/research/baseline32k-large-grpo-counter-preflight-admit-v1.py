"""Admit the frozen counter-only screen after the actual six-card lease clears."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    return dict(path=str(path), sha256=sha(path))


def main():
    assert os.sched_getaffinity(0) == {45}
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB, sample
    owners = sample(LAB)
    assert not owners['active_lab_jobs']
    assert all(all(row['type'] == 'G' for row in owners['gpus'][gpu]['owners'])
               for gpu in range(6))
    prep_path = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-PREP-v1.json'
    prep = json.loads(prep_path.read_text())
    assert prep['default_off'] is True and prep['dispatch_allowed'] is False
    assert prep['gpus'] == list(range(6)) and prep['cpu_threads'] == 2
    assert prep['max_ram_gib'] == 4 and prep['timeout_seconds'] == 480
    sources = {**prep['source_sha256'], str(prep_path): sha(prep_path),
               str(Path(__file__).resolve()): sha(__file__)}
    began = time.monotonic()
    size = sum(Path(path).stat().st_size for path in sources)
    assert size < 32 * 2**20
    for path, digest in sources.items():
        assert sha(path) == digest, 'Frozen source changed: ' + path
    review = write(HERE / 'baseline32k-large-grpo-counter-preflight-root-review-v1.json',
        dict(source_review_passed=True, blockers=[], reviewed_source_sha256=sources,
             checked_at_UTC=datetime.now(timezone.utc).isoformat(),
             source_scan_seconds=time.monotonic()-began, actual_source_bytes_read=size,
             current_owner_snapshot=owners, CPU_affinity=[45],
             decision='Test the actual unchanged passive recorder outside the original '
                      'collector4GiB address-space limit before service startup. '
                      'All six real leases and selected UUIDs remain required; '
                      'no actor, Docker, learner, quality or speed qualification.',
             configured_cap_seconds=3300, sampling_seconds_after_ready=10,
             declared_bound=dict(CPU_threads=2, RAM_GiB=4, wall_seconds=480),
             GPU6_excluded=True, numerical_qualified=False,
             pilot_quality_qualified=False, broader_quality_qualified=False,
             complete_cycle_qualified=False))
    admitted = dict(prep, default_off=False, dispatch_allowed=True,
                    root_source_admission=review,
                    source_sha256={**sources, review['path']:review['sha256']})
    ap = HERE / 'baseline32k-large-grpo-cycle-counter-preflight-admitted-v1.json'
    write(ap, admitted)
    fields = ('command', 'gpus', 'cpu_threads', 'worker_threads', 'max_ram_gib',
              'timeout_seconds', 'max_gpu_memory_mib', 'environment', 'kind',
              'diagnostic_timing', 'root_authorized_once', 'dispatch_allowed', 'decision')
    manifest = {key:admitted[key] for key in fields}
    manifest.update(label='baseline32k-large-grpo-counter-only-preflight-v1',
        source_sha256={**admitted['source_sha256'], str(ap):sha(ap)})
    print(json.dumps(write(HERE / 'baseline32k-large-grpo-counter-preflight-manifest-v1.json', manifest)))


if __name__ == '__main__':
    main()
