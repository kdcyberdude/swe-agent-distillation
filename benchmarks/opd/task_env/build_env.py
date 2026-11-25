"""Environment images for v2 tasks without a published image, built locally from a Dockerfile.

- env_recipe=openswe_dockerfile: OpenSWE publishes Dockerfiles, not images. Each starts `FROM openswe-python-X.Y`
  (OpenSWE's scripts/prepare_baseimg.py: continuumio/miniconda3:25.3.1-1 plus a conda env `testbed` with that
  Python, built here once per version and shared) and `COPY repo /testbed` (the repository at the base commit).
- env_recipe=published_image with an install recipe in ENV/rebuild_recipes.jsonl (rebench_recipes.py: the
  SWE-rebench `install_config`): rebuilt as `rebench_rebuild` instead of pulling the published image (about
  1.9 GB unique each, a conda env per task). `FROM opd-rebuild-python-X.Y` (openswe-python-X.Y plus compilers
  and git, shared), the repository at /testbed, then the recipe's pre_install, packages, pip_packages and install
  steps, as the SWE-rebench harness runs them.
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
import shlex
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
REBUILD_BASE = '''FROM openswe-python-{version}
RUN apt-get update && apt-get install -y -qq build-essential git && rm -rf /var/lib/apt/lists/*
ENV PIP_NO_CACHE_DIR=1
'''
REBUILD_RECIPES = ENV / 'rebuild_recipes.jsonl'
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
# apt-cacher-ng on the Docker bridge (cache in env/apt_cache): each Debian package crosses the uplink once.
APT_CACHE = 'http://172.17.0.1:3142'
LIMITS = ['--memory', '8g', '--memory-swap', '8g', '--cpu-shares', '2', '--label', 'opd_task_env=build', '--rm', '--force-rm']


def tag(task):
    return f'opd-env/{task.lower()}:env'


def rebuild_dockerfile(config):
    """The SWE-rebench harness's environment steps for one `install_config` (v1/leaderboard or V2 layout)."""
    version = config.get('python') or ''
    if not version and str(config.get('base_image_name', '')).startswith('python_base_'):
        digits = config['base_image_name'].removeprefix('python_base_')
        version = f'{digits[0]}.{digits[1:]}'
    version = '.'.join(version.split('.')[:2])
    if not re.fullmatch(r'\d\.\d+', version):
        return None
    lines = [f'FROM opd-rebuild-python-{version}', 'COPY repo /testbed', 'WORKDIR /testbed/',
             'ENV DEBIAN_FRONTEND=noninteractive']
    lines += [f'ENV {key}={json.dumps(str(value))}' for key, value in (config.get('env_vars') or {}).items()]

    def run(command):
        lines.append('RUN ' + json.dumps(['/bin/bash', '-lc', command]))
    if config.get('pre_install'):
        run(' && '.join(config['pre_install']) + ' && rm -rf /var/lib/apt/lists/*')
    packages = (config.get('packages') or '').strip()
    if packages == 'requirements.txt':
        for path in config.get('reqs_path') or []:
            run(f'if [ -f {shlex.quote(path)} ]; then pip install -r {shlex.quote(path)}; fi')
    elif packages == 'environment.yml':
        for path in config.get('env_yml_path') or []:
            run(f'conda env update -n testbed -f {shlex.quote(path)}')
    elif packages == 'Pipfile':
        run('pip install pipenv && pipenv install --dev --system --skip-lock')
    elif packages:
        run('pip install ' + packages)
    if config.get('pip_packages'):
        run('pip install ' + ' '.join(shlex.quote(str(p)) for p in config['pip_packages']))
    install = config.get('install') or []
    for command in [install] if isinstance(install, str) else install:
        if command.strip():
            run(command)
    return '\n'.join(lines) + '\n' + PYTEST


def recipes(rows):
    """task_id -> dict(repo, base_commit, dockerfile, recipe) for candidate rows this module builds."""
    out, openswe = {}, {}
    rebuild = {}
    if REBUILD_RECIPES.exists():
        rebuild = {r['task_id']: r['install_config'] for r in map(json.loads, REBUILD_RECIPES.read_text().splitlines())}
    for row in rows:
        if row.get('env_recipe') == 'published_image':
            dockerfile = rebuild.get(row['task_id']) and rebuild_dockerfile(rebuild[row['task_id']])
            if dockerfile:
                out[row['task_id']] = dict(repo=row['repo'], base_commit=row['base_commit'], dockerfile=dockerfile,
                                           recipe='rebench_rebuild', published=row['image'].removeprefix('docker.io/'))
        elif row.get('env_recipe') == 'openswe_dockerfile':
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


def apt_cache():
    """Build args routing apt (http://) through the apt-cacher-ng container, when it answers; pip's proxy and
    other local addresses stay direct. Proxy build args are not stored in the image."""
    host, port = APT_CACHE.split('/')[2].split(':')
    try:
        socket.create_connection((host, int(port)), timeout=5).close()
    except OSError:
        return []
    return [arg for name in ('http_proxy', 'HTTP_PROXY') for arg in ('--build-arg', f'{name}={APT_CACHE}')] + [
        arg for name in ('no_proxy', 'NO_PROXY') for arg in ('--build-arg', f'{name}={host},localhost,127.0.0.1')]


def docker_build(context, image, cpus, timeout, log):
    command = ['docker', 'build', '-t', image, '--cpuset-cpus', cpus, *LIMITS, *apt_cache(), str(context)]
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
    version = re.fullmatch(r'(openswe|opd-rebuild)-python-(\d+\.\d+)', name)
    if not version or image_id(name):
        return True, 'present'
    if version.group(1) == 'opd-rebuild':
        ok, message = base(f'openswe-python-{version.group(2)}', cpus, timeout)
        if not ok:
            return ok, message
    context = BUILD / 'base' / name
    context.mkdir(parents=True, exist_ok=True)
    template = BASE if version.group(1) == 'openswe' else REBUILD_BASE
    (context / 'Dockerfile').write_text(template.format(version=version.group(2)))
    return docker_build(context, name, cpus, timeout, context / 'build.log')


def checkout(repo, commit, target):
    """The repository at the base commit, fetched shallowly (entry.py removes .git before the actor starts)."""
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    git = ['git', '-C', str(target)]
    for command in (git + ['init', '-q'], git + ['fetch', '-q', '--depth', '1', f'https://github.com/{repo}', commit],
                    git + ['-c', 'advice.detachedHead=false', 'checkout', '-q', 'FETCH_HEAD']):
        done = subprocess.run(command, capture_output=True, text=True, timeout=1800,
                              env=dict(os.environ, GIT_TERMINAL_PROMPT='0', GIT_LFS_SKIP_SMUDGE='1'))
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
        dockerfile = recipe['dockerfile']
        parent = parent_of(dockerfile)
        with bases or contextlib.nullcontext():
            ok, message = base(parent, cpus)
        if not ok:
            return False, f'base_build_failed: {parent}: {message}'
        shared = None
        if recipe['recipe'] == 'rebench_rebuild':
            # The repository's first rebuilt image is the parent of its later tasks: their own layers then hold
            # only the repository and the packages that differ (pip skips satisfied requirements).
            shared = 'opd-repobase/' + re.sub(r'[^a-z0-9]+', '-', recipe['repo'].lower()) + ':' + parent.split('-')[-1]
            if image_id(shared):
                dockerfile = dockerfile.replace(f'FROM {parent}\nCOPY repo /testbed',
                                                f'FROM {shared}\nRUN rm -rf /testbed\nCOPY repo /testbed', 1)
                recipe['parent'] = shared
        (context / 'Dockerfile').write_text(proxied(dockerfile) if recipe['recipe'] in
                                            ('openswe_dockerfile', 'rebench_rebuild') else dockerfile)
        log = BUILD / 'logs' / f'{task}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text('')
        ok, message = docker_build(context, tag(task), cpus, timeout, log)
        if ok and shared and not image_id(shared):
            subprocess.run(['docker', 'tag', tag(task), shared], capture_output=True)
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
