"""Queue-owned single-GPU check of the native-container CUDA trace transport."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import time

from gpu_queue import UUIDS
from inference_adk_profile_probe import NSYS

IMAGE = 'sha256:bfbd20c53bba1d3430fb1a1d554a254813d1b26d446b1ce53be1f8c175609399'


def docker_command(prepared, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != UUIDS[0]:
        raise ValueError('This transport proof requires an admitted lease for physical GPU0 only')
    return ['docker', 'run', '--rm', '--name', 'e2b-nsys-transport-v207', '--pull=never',
        '--network=none', '--read-only', '--cap-drop=ALL', '--user=1000:1000',
        '--cpus=2', '--cpuset-cpus='+','.join(map(str, sorted(os.sched_getaffinity(0)))),
        '--memory=3500m', '--pids-limit=128', '--gpus', 'device='+UUIDS[0],
        '--env', 'CUDA_VISIBLE_DEVICES='+UUIDS[0],
        '--tmpfs', '/tmp:rw,nosuid,size=512m', '--env', 'HOME=/tmp',
        '--env', 'OMP_NUM_THREADS=1', '--env', 'OPENBLAS_NUM_THREADS=1',
        '--env', 'CUDA_CACHE_PATH=/kaggle/working/cuda_cache',
        '--mount', f'type=bind,src={NSYS.parent.parent},dst=/nsys,readonly',
        '--mount', f'type=bind,src={prepared},dst=/probe,readonly',
        '--mount', f'type=bind,src={output},dst=/kaggle/working',
        '--entrypoint=/usr/bin/python3', IMAGE, '/probe/nsys_python.py', '/probe/target.py']


def run(prepared, output):
    output.mkdir(exist_ok=False)
    command = docker_command(prepared, output)
    (output/'command.json').write_text(json.dumps(command, indent=2)+'\n')
    started = time.monotonic()
    with (output/'docker.log').open('w') as log:
        try:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=65)
        finally:
            subprocess.run(['docker', 'rm', '-f', 'e2b-nsys-transport-v207'], capture_output=True, timeout=10)
    capture = output/'nsys_capture'
    records = {p.name: json.loads(p.read_text()) for p in capture.glob('*.json')}
    tables = {}
    database = capture/'capture.sqlite'
    if database.exists():
        with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as db:
            names = [row[0] for row in db.execute("select name from sqlite_master where type='table'")]
            for name in names:
                if name.startswith(('CUPTI_', 'TARGET_INFO_CUDA_')):
                    tables[name] = dict(columns=[row[1] for row in db.execute(f'pragma table_info("{name}")')],
                        rows=db.execute(f'select count(*) from "{name}"').fetchone()[0])
    passed = result.returncode == 0 and records.get('target_done.json', {}).get('exit_code') == 0 and any(
        name.startswith('CUPTI_ACTIVITY_KIND_') and ('KERNEL' in name or 'GRAPH' in name) and table['rows']
        for name, table in tables.items())
    receipt = dict(exit_code=result.returncode, wall_seconds=time.monotonic()-started, records=records,
        tables=tables, passed=passed, scope='One tiny CUDA transport/lifetime proof; no model, task-quality or performance claim.')
    (output/'completion.json').write_text(json.dumps(receipt, indent=2)+'\n')
    for path in capture.glob('*.json'):
        shutil.copyfile(path, output/path.name)
    if not passed:
        raise RuntimeError('CUDA transport proof failed; inspect retained logs/schema before a loaded trace')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    run(args.prepared, args.output)
