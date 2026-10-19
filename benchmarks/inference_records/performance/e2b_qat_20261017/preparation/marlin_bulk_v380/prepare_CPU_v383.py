"""Add the native-template constexpr compile flag after retaining CPU382."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[5]
CODE = ROOT / 'benchmarks/training_perf'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    old = json.loads((HERE / 'CPU_job_v382.json').read_text())
    plan = json.loads((HERE / 'build_plan_v382.json').read_text())
    failure = json.loads((HERE / 'failure_v382.json').read_text())
    assert failure['exit_code'] == 1 and failure['compiler_started']
    module = CODE / 'inference_adk_qat_marlin_bulk.py'
    snapshot = Path(failure['record']) / 'sources' / old['source_sha256'][str(module)]
    before = "'-std=c++20', '-O3', '-shared'"
    after = "'-std=c++20', '-O3', '--expt-relaxed-constexpr', '-shared'"
    assert snapshot.read_text().replace(before, after) == module.read_text()
    plan['work'] = plan['work'].replace('_v382', '_v383')
    added = (module, Path(__file__), HERE / 'failure_v382.json')
    plan['source_sha256'].update({str(p): sha(p) for p in added})
    assert all(sha(path) == digest for path, digest in plan['source_sha256'].items())
    path = HERE / 'build_plan_v383.json'
    write(path, plan)
    old.update(label=old['label'].replace('-v382', '-v383'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(module), '--plan', str(path), '--output', '{output}'],
        decision=old['decision'] + ' Retry382 only adds NVCC --expt-relaxed-constexpr required by native ScalarType constant expressions; exact inverse verified. No precision or kernel-source changes.')
    old['source_sha256'].update({str(p): sha(p) for p in (*added, path)})
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v383.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']))))
