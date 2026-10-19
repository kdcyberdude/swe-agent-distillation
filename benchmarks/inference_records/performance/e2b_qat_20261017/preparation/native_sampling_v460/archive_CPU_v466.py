"""Retain completed CPU463 evidence without moving the original Alex inputs."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[6]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
JOB = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b-QAT-native-sampling-closure-CPU-v463'
DEST = BASE / 'runs_native_sampling_CPU_v463'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


receipt = json.loads((JOB / 'receipt.json').read_text())
assert receipt['exit_code'] == 0 and not receipt['timed_out']
report = json.loads((JOB / 'worker/results/comparison.json').read_text())
assert report['capture_integrity_passed'] and report['completed_requests'] == 240
files = []
for path in sorted(JOB.rglob('*')):
    if not path.is_file():
        continue
    assert path.stat().st_size < 32 * 2**20, path
    relative = path.relative_to(JOB)
    target = DEST / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        assert sha(target) == sha(path), target
    else:
        shutil.copy2(path, target)
    digest = sha(path)
    assert sha(target) == digest
    files.append(dict(path=str(relative), sha256=digest, bytes=path.stat().st_size))
manifest = dict(files=files, original_job=str(JOB), full_logit_tensors_on_Alex=True,
    original_GPU_tensor_manifests=['runs_native_sampling_A_v461/retention_manifest.json',
                                  'runs_native_sampling_B_v462/retention_manifest.json'])
(DEST / 'retention_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
paths = [str(DEST / f['path']) for f in files] + [str(DEST / 'retention_manifest.json')]
ignored = subprocess.run(['git', 'check-ignore', '--stdin'], input='\n'.join(paths) + '\n',
    text=True, capture_output=True)
assert ignored.returncode == 1 and not ignored.stdout, ignored.stdout
print(json.dumps(dict(retained_files=len(files), bytes=sum(f['bytes'] for f in files),
    Git_visible=True, capture_integrity_passed=True, logit_rows=report['compared_same_prefix_logit_rows'])))
