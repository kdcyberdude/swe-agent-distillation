"""Validate the rebuilt collector's static chip/metric plans without device collection."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def sha(path):
    with path.open('rb') as handle:
        return hashlib.file_digest(handle,'sha256').hexdigest()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--build',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    proof = json.loads((a.build/'result.json').read_text())
    binary = Path(proof['binary'])
    if not proof['passed'] or sha(binary) != proof['binary_sha256']:
        raise ValueError('Unchanged successful CPU collector rebuild required')
    for name,digest in proof['libraries_sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Official linked profiler library changed')
    rows = []
    for chip in ('gb202','ad102'):
        result = subprocess.run([str(binary),'--offline',chip],capture_output=True,
            text=True,timeout=30,env=dict(os.environ,CUDA_VISIBLE_DEVICES=''))
        (a.output/(chip+'.stdout')).write_text(result.stdout)
        (a.output/(chip+'.stderr')).write_text(result.stderr)
        rows.append(dict(chip=chip,exit_code=result.returncode,
                         events=[json.loads(line) for line in result.stdout.splitlines()]))
    passed = all(row['exit_code'] == 0 for row in rows)
    (a.output/'result.json').write_text(json.dumps(dict(passed=passed,chips=rows,
        device_collection_attempts=0,
        scope='Static CUPTI/NVPerf host metric-plan validation with no visible CUDA devices. This does not test counter permission or collect GPU data; no denied device-profiler retry or driver/capability changes.'),indent=2)+'\n')
    if not passed:
        raise ValueError('Static chip metric plan failed; retain exact unsupported/error evidence')
