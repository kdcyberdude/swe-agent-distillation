"""Retry the retained precompiler failure with the workspace container UID."""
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
    old = json.loads((HERE / 'CPU_job_v381.json').read_text())
    plan = json.loads((HERE / 'build_plan_v381.json').read_text())
    failure = json.loads((HERE / 'failure_v381.json').read_text())
    assert failure['exit_code'] == 1 and not failure['compiler_started']
    module = CODE / 'inference_adk_qat_marlin_bulk.py'
    snapshot = Path(failure['record']) / 'sources' / old['source_sha256'][str(module)]
    before = "        '--read-only', '--cap-drop=ALL', '--name', name, '--cpus=1', '--memory=8g',"
    after = "        '--read-only', '--cap-drop=ALL', '--user', f'{os.getuid()}:{os.getgid()}',\n        '--name', name, '--cpus=1', '--memory=8g',"
    assert snapshot.read_text().replace(before, after) == module.read_text()
    plan['work'] = plan['work'].replace('_v381', '_v382')
    added = (module, Path(__file__), HERE / 'failure_v381.json')
    plan['source_sha256'].update({str(p): sha(p) for p in added})
    assert all(sha(path) == digest for path, digest in plan['source_sha256'].items())
    path = HERE / 'build_plan_v382.json'
    write(path, plan)
    old.update(label=old['label'].replace('-v381', '-v382'),
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), str(module), '--plan', str(path), '--output', '{output}'],
        decision=old['decision'] + ' Retry381 only changes container UID/GID to the workspace user after a retained pre-NVCC output-permission failure; exact source inverse verified.')
    old['source_sha256'].update({str(p): sha(p) for p in (*added, path)})
    sys.path.insert(0, str(CODE))
    from gpu_queue import validate
    validate(old)
    write(HERE / 'CPU_job_v382.json', old)
    print(json.dumps(dict(prepared=True, source_pins=len(old['source_sha256']))))
