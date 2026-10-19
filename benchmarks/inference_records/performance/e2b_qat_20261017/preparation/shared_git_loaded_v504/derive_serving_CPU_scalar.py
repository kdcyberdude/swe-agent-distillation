"""Reproduce the registered serving-process CPU scalar from retained host counters."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
closed = json.loads((HERE / 'closed_audit_v505.json').read_text())
run = Path(closed['run'])
window = json.loads((run / 'performance/window.json').read_text())
path = run / 'performance/host_resources.jsonl'
with path.open() as stream:
    samples = [row for line in stream if window['start_monotonic'] <=
        (row := json.loads(line))['monotonic_ns'] / 1e9 <= window['end_monotonic']]
first, last = samples[0], samples[-1]
seconds = (last['monotonic_ns'] - first['monotonic_ns']) / 1e9
assert math.isclose(seconds, closed['host']['observed_seconds'], abs_tol=1e-9)
left = {row['pid']: row for row in first['serving_processes']}
right = {row['pid']: row for row in last['serving_processes']}
assert left.keys() == right.keys() and len(left) == 16
assert not any('error' in row for sample in samples for row in sample['serving_processes'])
assert first['CPU_ticks_per_second'] == last['CPU_ticks_per_second']
per_process = []
for pid, a in left.items():
    b = right[pid]
    assert a['comm'] == b['comm'] and a['start_ticks'] == b['start_ticks']
    ticks = b['user_ticks'] + b['system_ticks'] - a['user_ticks'] - a['system_ticks']
    assert ticks >= 0
    per_process.append(dict(pid=pid, comm=a['comm'],
        mean_CPU_cores=ticks / first['CPU_ticks_per_second'] / seconds))
original = json.loads((HERE / 'serving_CPU_scalar.json').read_text())
assert original['per_process'] == per_process
assert math.isclose(sum(row['mean_CPU_cores'] for row in per_process),
    original['mean_registered_serving_CPU_cores'], rel_tol=1e-12)
assert original['mean_whole_container_CPU_cores'] == closed['host']['average_cores']
assert math.isclose(original['mean_whole_container_CPU_cores'] - original['mean_registered_serving_CPU_cores'],
    original['residual_other_CPU_cores'], rel_tol=1e-12)
def sha(p):
    with p.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()
record = HERE.parents[1] / 'runs_shared_git_loaded_v504' / run.name
manifest = json.loads((record / 'hardware_artifact_manifest.json').read_text())
assert manifest[str(path)]['sha256'] == sha(path)
proof = dict(passed=True, host_samples=len(samples), observed_seconds=seconds,
    original_registered_serving_processes=len(left), all_registered_PIDs_valid_all_samples=True,
    tick_hz=first['CPU_ticks_per_second'], scalar_exactly_reproduced=True,
    source_sha256={str(p): sha(p) for p in [path, HERE / 'serving_CPU_scalar.json',
        HERE / 'closed_audit_v505.json', Path(__file__)]},
    scope='Same audited interior118.745second CPU counter interval. Registered original serving '
        'PIDs consume3.567cores of24.520whole-container cores. The20.953core residual includes '
        'actors/tools/grading/preload and processes absent from the initial snapshot. This is '
        'neither causal CPU-starvation evidence nor a measurement of GPU-ready work.')
target = HERE / 'serving_CPU_scalar_provenance.json'
if target.exists():
    assert json.loads(target.read_text()) == proof
else:
    target.write_text(json.dumps(proof, indent=2) + '\n')
print(json.dumps(proof))
