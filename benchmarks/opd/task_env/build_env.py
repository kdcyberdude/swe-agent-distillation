"""Environment images for v2 tasks without a published image, built locally from a Dockerfile.

- env_recipe=openswe_dockerfile: OpenSWE publishes Dockerfiles, not images. Each starts `FROM openswe-python-X.Y`
  (OpenSWE's scripts/prepare_baseimg.py: continuumio/miniconda3:25.3.1-1 plus a conda env `testbed` with that
  Python, built here once per version and shared) and `COPY repo /testbed` (the repository at the base commit).
- no env_recipe (ecosystem tasks): derived from the training actor image, whose Python already carries the
  competition repos' dependencies; the task image adds only the repository at /testbed. Validation decides
  whether that environment fits the task.
A task image adds only its own layers. Builds use the legacy builder, which takes CPU and memory limits, and
run with network (they install packages); the checks themselves run without network.

    python benchmarks/opd/task_env/build_env.py --task httpx_1170 --cpus 32-33
"""
import argparse
import contextlib
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ENV, image_id  # noqa: E402

V2 = Path('/alex/gemma_swe_artifacts/opd_tasks_20261125/v2')
OPENSWE = V2 / 'download/openswe/openswe_oss.jsonl'
TRAIN_ENV = 'gemma-swe-train-env:20261123-v3'
BUILD = ENV / 'build'
BASE = '''FROM continuumio/miniconda3:25.3.1-1
RUN apt update && rm -rf /var/lib/apt/lists/*
RUN conda create -n testbed python={version} -y; \\
 echo "conda activate testbed" >> ~/.bashrc; \\
 conda activate testbed; \\
 pip config set global.index-url https://pypi.org/simple/;
'''
DERIVED = f'''FROM {TRAIN_ENV}
COPY repo /testbed
WORKDIR /testbed
ENV PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
'''
# The official verifier runs `python -m pytest`; some OpenSWE environments test with another runner.
PYTEST = '''
RUN ["/bin/bash", "-lc", "python -m pytest --version >/dev/null 2>&1 || pip install -q pytest"]
'''
# A PyPI caching proxy on the Docker bridge (env/pypi_proxy.log; proxpi), so packages that many builds install
# cross the 100 Mb/s uplink once. Used only while building; the image ends with pypi.org as its index again.
PYPI_PROXY = 'http://172.17.0.1:5181/index/'
LIMITS = ['--memory', '8g', '--memory-swap', '8g', '--label', 'opd_task_env=build', '--rm', '--force-rm']


def tag(task):
    return f'opd-env/{task.lower()}:env'


def recipes(rows):
    """task_id -> dict(repo, base_commit, dockerfile, recipe) for candidate rows this module builds."""
    out, openswe = {}, {}
    for row in rows:
        if row.get('env_recipe') == 'openswe_dockerfile':
            openswe[row['instance_id']] = row['task_id']
        elif row.get('env_recipe') is None:
            out[row['task_id']] = dict(repo=row['repo'], base_commit=row['base_commit'], dockerfile=DERIVED,
                                       recipe='training_env_derived')
    if openswe:
        with OPENSWE.open() as stream:  # 3 GB: only matching lines are parsed.
            for line in stream:
                match = re.search(r'"instance_id": "([^"]+)"', line[:300])
                if match and match.group(1) not in openswe:
                    continue
                row = json.loads(line)
                if row['instance_id'] in openswe:
                    out[openswe[row['instance_id']]] = dict(repo=row['repo'], base_commit=row['base_commit'],
                                                            dockerfile=row['Dockerfile'] + PYTEST,
                                                            recipe='openswe_dockerfile')
    return out


def unmirrored(dockerfile, index='https://pypi.org/simple/'):
    """`dockerfile` without Alibaba Cloud's internal mirror (reachable only inside Alibaba Cloud): its PyPI
    becomes `index`, a sed that points apt at it leaves the sources unchanged, and its Debian/Ubuntu archives
    become the public ones."""
    dockerfile = re.sub(r'https?://mirrors\.cloud\.aliyuncs\.com/pypi/simple/?', index, dockerfile)
    dockerfile = re.sub(r'(trusted[-_]host[\s=]+)mirrors\.cloud\.aliyuncs\.com', r'\g<1>' + index.split('/')[2].split(':')[0],
                        dockerfile)
    dockerfile = re.sub(r's([|#/,])([^|#/,\s]+)\1(?:https?://)?mirrors\.cloud\.aliyuncs\.com\1', r's\1\2\1\2\1',
                        dockerfile)
    dockerfile = dockerfile.replace('mirrors.cloud.aliyuncs.com/debian', 'deb.debian.org/debian')
    return dockerfile.replace('mirrors.cloud.aliyuncs.com/ubuntu', 'archive.ubuntu.com/ubuntu')


def proxied(dockerfile):
    """`dockerfile` installing from PYPI_PROXY when it answers; unchanged otherwise."""
    host, port = PYPI_PROXY.split('/')[2].split(':')
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
    except OSError:
        return unmirrored(dockerfile)
    dockerfile = unmirrored(dockerfile, PYPI_PROXY)
    dockerfile = re.sub(r'^(FROM\s.*)$', rf'\1\nENV PIP_INDEX_URL={PYPI_PROXY} PIP_TRUSTED_HOST={host}', dockerfile,
                        flags=re.M)
    return dockerfile + '\nENV PIP_INDEX_URL=https://pypi.org/simple/ PIP_TRUSTED_HOST=pypi.org\n'


def parent_of(dockerfile):
    return re.search(r'^FROM\s+(\S+)', dockerfile, re.M).group(1)


def docker_build(context, image, cpus, timeout, log):
    command = ['docker', 'build', '-t', image, '--cpuset-cpus', cpus, *LIMITS, str(context)]
    try:
        with open(log, 'a') as stream:
            done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout,
                                  env=dict(os.environ, DOCKER_BUILDKIT='0'))
    except subprocess.TimeoutExpired:
        return False, f'timed out after {timeout}s'
    tail = Path(log).read_text(errors='replace').strip().splitlines()[-3:]
    return done.returncode == 0, ' | '.join(tail)[-300:]


def base(name, cpus, timeout=3600):
    """`openswe-python-X.Y` as OpenSWE builds it; other FROM images are pulled by the build itself."""
    version = re.fullmatch(r'openswe-python-(\d+\.\d+)', name)
    if not version or image_id(name):
        return True, 'present'
    context = BUILD / 'base' / name
    context.mkdir(parents=True, exist_ok=True)
    (context / 'Dockerfile').write_text(BASE.format(version=version.group(1)))
    return docker_build(context, name, cpus, timeout, context / 'build.log')


def checkout(repo, commit, target):
    """The repository at the base commit, fetched shallowly (entry.py removes .git before the actor starts)."""
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    git = ['git', '-C', str(target)]
    for command in (git + ['init', '-q'], git + ['fetch', '-q', '--depth', '1', f'https://github.com/{repo}', commit],
                    git + ['-c', 'advice.detachedHead=false', 'checkout', '-q', 'FETCH_HEAD']):
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800,
                              env=dict(os.environ, GIT_TERMINAL_PROMPT='0'))
        if done.returncode:
            return (done.stderr or done.stdout).strip()[-250:]
    return None


def build(task, recipe, cpus, timeout=3600, bases=None):
    """(ok, message): the image `tag(task)`. `bases` serialises base-image builds between threads."""
    if image_id(tag(task)):
        return True, 'present'
    context = BUILD / 'ctx' / task
    try:
        error = checkout(recipe['repo'], recipe['base_commit'], context / 'repo')
        if error:
            return False, 'checkout_failed: ' + error
        (context / 'Dockerfile').write_text(proxied(recipe['dockerfile']) if recipe['recipe'] == 'openswe_dockerfile'
                                            else recipe['dockerfile'])
        parent = parent_of(recipe['dockerfile'])
        with bases or contextlib.nullcontext():
            ok, message = base(parent, cpus)
        if not ok:
            return False, f'base_build_failed: {parent}: {message}'
        log = BUILD / 'logs' / f'{task}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('')
        ok, message = docker_build(context, tag(task), cpus, timeout, log)
        return ok, message if ok else 'build_failed: ' + message
    finally:
        shutil.rmtree(context, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--task', required=True, help='task_id in v2/candidates.jsonl')
    parser.add_argument('--cpus', default='32-33')
    args = parser.parse_args()
    rows = [r for r in map(json.loads, (V2 / 'candidates.jsonl').read_text().splitlines()) if r['task_id'] == args.task]
    began = time.monotonic()
    ok, message = build(args.task, recipes(rows)[args.task], args.cpus)
    print(json.dumps(dict(ok=ok, message=message, seconds=round(time.monotonic() - began, 1))))


if __name__ == '__main__':
    main()
