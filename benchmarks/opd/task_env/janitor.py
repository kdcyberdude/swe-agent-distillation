"""Root-disk janitor for the task-env validator, running beside it (never stops it).

Every 10 minutes: repository parents (opd-repobase/*) of the SWE-rebench rebuilds (no longer made),
untagged images left by this validator's own builds (label opd_task_env=build: a rebuilt tag leaves the
previous image behind) and its exited containers (label opd_task_env), the last two older than two hours so
no running build or check is touched. Nothing else on the machine is removed. Log: ENV/janitor.jsonl.

    nohup nice -n 19 python3 benchmarks/opd/task_env/janitor.py &
"""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV  # noqa: E402

AGE = timedelta(hours=2)


def created(text):
    """`docker ... --format {{.CreatedAt}}`: '2026-11-25 23:59:20 +0530 IST'."""
    return datetime.strptime(' '.join(text.split()[:3]), '%Y-%m-%d %H:%M:%S %z')


def old(lines):
    cutoff = datetime.now(timezone.utc) - AGE
    return [line.split()[0] for line in lines if line.strip() and created(' '.join(line.split()[1:])) < cutoff]


def sweep():
    images = subprocess.run(['docker', 'images', '--filter', 'dangling=true', '--filter', 'label=opd_task_env=build',
                             '--format', '{{.ID}} {{.CreatedAt}}'], capture_output=True, text=True).stdout
    containers = subprocess.run(['docker', 'ps', '-a', '--filter', 'label=opd_task_env', '--filter', 'status=exited',
                                 '--format', '{{.ID}} {{.CreatedAt}}'], capture_output=True, text=True).stdout
    removed = dict(containers=0, images=0, repobases=0)
    # Rebuilt images are archived on /alex; their shared parents are untagged here (layers still used by a
    # kept image stay until that image leaves).
    bases = subprocess.run(['docker', 'images', 'opd-repobase/*', '--format', '{{.Repository}}:{{.Tag}}'],
                           capture_output=True, text=True).stdout.split()
    for name in bases:
        removed['repobases'] += subprocess.run(['docker', 'rmi', name], capture_output=True).returncode == 0
    for container in old(containers.splitlines()):
        removed['containers'] += subprocess.run(['docker', 'rm', container], capture_output=True).returncode == 0
    for image in sorted(set(old(images.splitlines()))):
        removed['images'] += subprocess.run(['docker', 'rmi', image], capture_output=True).returncode == 0
    return removed


def main():
    while True:
        removed = sweep()
        with (ENV / 'janitor.jsonl').open('a') as stream:
            stream.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(), **removed,
                                         root_free_gib=round(shutil.disk_usage('/').free / 2**30))) + '\n')
        time.sleep(600)


if __name__ == '__main__':
    main()
