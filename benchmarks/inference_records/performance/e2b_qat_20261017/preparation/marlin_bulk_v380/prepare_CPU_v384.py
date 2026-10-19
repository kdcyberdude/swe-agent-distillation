"""Select the installed compiler matching the selected CUDA headers/runtime."""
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
    old = json.loads((HERE / 'CPU_job_v383.json').read_text())
    plan = json.loads((HERE / 'build_plan_v383.json').read_text())
    failure = json.loads((HERE / 'failure_v383.json').read_text())
    assert failure['exit_code'] == 1 and failure['device_assembly_passed']
    module = CODE / 'inference_adk_qat_marlin_bulk.py'
    snapshot = Path(failure['record']) / 'sources' / old['source_sha256'][str(module)]
    before, after = "argv = ['/usr/local/cuda/bin/nvcc',", "argv = [str(cuda / 'bin/nvcc'),"
    assert snapshot.read_text().replace(before, after) == module.read_text()
    plan['work'] = plan['work'].replace('_v383', '_v384')
    added = (module, Path(__file__), HERE / 'failure_v383.json')
    plan['source_sha256'].update({str(p): sha(p) for p in added})
    assert all(sha(path) == digest for path, digest in plan['source_sha256'].items())
    path = HERE / 'build_plan_v384.json'
    write(path, plan)
    old.update(label=old['label'].replace('-v383', '-v384'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(module), '--plan', str(path), '--output', '{output}'],
        decision=old['decision'] + ' Retry383 only uses installed pipNVCC13.4.92 matching selected pipheaders/runtime instead of systemNVCC13.0.88; exact inverse verified. Both device specializations previously assembled. No package, kernel or precision change.')
    old['source_sha256'].update({str(p): sha(p) for p in (*added, path)})
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v384.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']))))
