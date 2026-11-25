"""Container side of an external-task actor: the task's published image plus the ADK runtime bundle.

Runs as root on /opt/adk/bin/python (the bundle, mounted read-only). /reproduction holds the harness
sources and this directory.

    entry.py serve                      actor for training (OPD_TASK_PYTHON / OPD_TASK_REPO set by run.py)
    entry.py validate --instance ID     admission checks; writes /out/result.json and /out/snapshot.tgz

`prepare` makes the image's environment usable by the harness: the repository copy the image was built
from (REPO) loses its .git (it can hold later commits) and is closed to the acting UID, and a .pth hook
in the image's interpreter maps imports from REPO to the episode workspace (workspace_hook.py).
"""
import argparse
import asyncio
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

HERE = Path(__file__).resolve().parent
WORK = Path('/kaggle/working')
PRIVATE = ['swegemma', 'adk_eval_core', 'adk_submission']
SITE = Path('/opt/adk/lib/python3.12/site-packages')
NOOP = ('diff --git a/NOOP_CONTROL.txt b/NOOP_CONTROL.txt\nnew file mode 100644\n--- /dev/null\n'
        '+++ b/NOOP_CONTROL.txt\n@@ -0,0 +1 @@\n+no-op control\n')
GIT_ENV = dict(os.environ, GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='safe.directory', GIT_CONFIG_VALUE_0='*',
               GIT_TERMINAL_PROMPT='0')


# Leak checks (grader side, as root, outside the acting UID's view). Paths not scanned: the harness, the
# bundle, gold inputs, validator output and the episode workspaces.
SCAN_SKIP = ('/proc', '/sys', '/dev', '/out', '/private-input', '/reproduction', '/opt/adk', '/opt/adk-python',
             '/wheelhouse', '/task_env', '/kaggle', '/submission-source')
ARCHIVES = ('.whl', '.tar.gz', '.tgz', '.zip', '.egg', '.tar.bz2', '.conda')
SITE_DIRS = ('site-packages', 'dist-packages', '_vendor', 'vendor', 'vendored', '_vendored', 'extern', '_extern')
GENERIC = {'tests', 'test', 'testing', 'docs', 'doc', 'examples', 'example', 'scripts', 'benchmarks', 'tools', 'src',
           'lib', 'setup', 'conftest'}
CACHES = ('/root/.cache/pip', '/root/.cache/uv', '/root/.cache/pypoetry', '/root/.cache/pipenv', '/tmp/pip-*',
          '/home/*/.cache/pip', '/home/*/.cache/uv')
# Mount points an actor container may have (training, inference and validation); the others must not exist.
MOUNTS_RO = {'/opt/adk', '/opt/adk-python', '/wheelhouse', '/task_env', '/reproduction', '/private-input/data',
             '/private-input/wheels', '/submission-source'}
MOUNTS_RW = {'/out', '/kaggle/working', '/kaggle/working/episodes', '/etc/hosts', '/etc/hostname', '/etc/resolv.conf'}


def normalized(name):
    return re.sub(r'[-_.]+', '_', name.lower())


def patch_paths(patch):
    return sorted({line[6:].strip() for line in patch.splitlines() if line.startswith(('+++ b/', '--- a/'))})


def fix_lines(patches, minimum=20):
    """Added lines of the gold and test patches long enough to identify the fix."""
    lines = []
    for patch in patches:
        for line in patch.splitlines():
            if line.startswith('+') and not line.startswith('+++'):
                text = line[1:].strip()
                if len(text) >= minimum and sum(c.isalnum() for c in text) >= 10 and text not in lines:
                    lines.append(text)
    return lines


def grep(files, lines):
    """{file: {lines it contains}} over text files (grep -F, binary files skipped)."""
    found = {}
    if not files or not lines:
        return found
    with tempfile.TemporaryDirectory() as temporary:
        patterns = Path(temporary) / 'patterns'
        patterns.write_text('\n'.join(lines) + '\n')
        listing = Path(temporary) / 'files'
        listing.write_bytes(b'\0'.join(os.fsencode(f) for f in files) + b'\0')
        done = subprocess.run(f'xargs -0 -n 1000 grep -IZoF -f {patterns} -- < {listing}', shell=True,
                              capture_output=True)
    for record in done.stdout.split(b'\n'):
        if b'\0' in record:
            path, match = record.split(b'\0', 1)
            found.setdefault(os.fsdecode(path), set()).add(match.decode(errors='replace'))
    return found


def tree(root, skip=()):
    """(directory, dirs, files) under root, not following links, without the `skip` paths."""
    for directory, dirs, files in os.walk(root):
        dirs[:] = [d for d in dirs if os.path.join(directory, d) not in skip
                   and not os.path.islink(os.path.join(directory, d))]
        yield directory, dirs, files


def package_tops(workspace, paths):
    """Top-level packages or modules of the repository that the gold patch changes."""
    tops = set()
    for path in paths:
        if not path.endswith('.py'):
            continue
        parts = path.split('/')
        for index in range(len(parts) - 1):
            if Path(workspace, *parts[:index + 1], '__init__.py').is_file():
                tops.add(parts[index])
                break
        else:
            if len(parts) == 1 or (len(parts) == 2 and parts[0] == 'src'):
                tops.add(parts[-1][:-3])
    return sorted(tops - GENERIC)


def leak_scan(root, lines, tops, dists, skip, repo=None):
    """Copies of the task's own package outside the workspace (site-packages, vendored, archives, eggs, other .git
    directories) and files containing a distinctive line of the fix."""
    dists = {normalized(d) for d in dists if d}
    copies, files = [], []
    for directory, dirs, names in tree(root, skip):
        if repo and (directory == repo or directory.startswith(repo + '/')):
            files += [os.path.join(directory, n) for n in names]  # The image's own checkout: content only.
            continue
        site = os.path.basename(directory) in SITE_DIRS
        for name in dirs:
            path = os.path.join(directory, name)
            if name == '.git' or (site and name in tops and os.path.isfile(os.path.join(path, '__init__.py'))):
                copies.append(path)
            elif name.lower().endswith('.egg') and any(normalized(name).startswith(d + '_') for d in dists):
                copies.append(path)
        for name in names:
            path = os.path.join(directory, name)
            files.append(path)
            if site and name.endswith('.py') and name[:-3] in tops:
                copies.append(path)
            elif name.lower().endswith(ARCHIVES) and any(re.match(re.escape(d) + r'_\d', normalized(name))
                                                         for d in dists):
                copies.append(path)
    files = [f for f in files if os.path.isfile(f) and not os.path.islink(f) and os.path.getsize(f) < 20 * 2**20]
    # A copy of the fixed code holds several of the fix's lines; one shared line (a test name, a common idiom) in
    # an unrelated file is not a leak. A fix with a single distinctive line counts every file holding it.
    need = min(2, len(lines))
    hits = {f: sorted(found) for f, found in grep(files, lines).items() if len(found) >= need}
    return dict(lines=len(lines), tops=sorted(tops), files_scanned=len(files), copies=sorted(copies)[:20],
                fix_hits={f: hits[f][:3] for f in sorted(hits)[:10]})


def git_check(ws, sha):
    """The workspace history ends at the base commit: no other refs, tags, stashes or unreachable objects."""
    problems = []
    if git('rev-parse', 'HEAD', cwd=ws) != sha:
        problems.append('head_not_base')
    if git('rev-list', '--all', '--count', cwd=ws) != git('rev-list', 'HEAD', '--count', cwd=ws):
        problems.append('commits_beyond_head')
    refs = git('for-each-ref', '--format=%(refname)', cwd=ws).split()
    if refs != ['refs/heads/main']:
        problems.append(f'refs {refs[:5]}')
    if git('fsck', '--unreachable', '--no-reflogs', '--no-progress', cwd=ws, check=False):
        problems.append('unreachable_objects')
    if git('reflog', 'show', '--all', cwd=ws, check=False):
        problems.append('reflog_entries')
    newest = max(map(int, git('log', '--all', '--format=%ct', cwd=ws).split() or ['0']))
    if newest > int(git('log', '-1', '--format=%ct', sha, cwd=ws)):
        problems.append('newer_commit_dates')
    return problems


def network_blocked():
    """(True, None) when DNS and outbound connections fail, as they must in an actor."""
    import socket
    try:
        socket.getaddrinfo('pypi.org', 443)
        return False, 'dns resolves pypi.org'
    except OSError:
        pass
    for host in ('151.101.0.223', '140.82.112.3', '1.1.1.1'):  # PyPI (Fastly), GitHub, Cloudflare
        try:
            socket.create_connection((host, 443), timeout=5).close()
            return False, f'connects to {host}:443'
        except OSError:
            pass
    return True, None


def mounts():
    """Mount problems: unexpected bind mounts, or writable ones that must be read-only."""
    problems = []
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        point, options = fields[4], fields[5].split(',')
        fstype = fields[fields.index('-') + 1]
        if fstype in ('overlay', 'proc', 'sysfs', 'tmpfs', 'devpts', 'mqueue', 'cgroup', 'cgroup2', 'shm'):
            continue
        if point in MOUNTS_RO:
            if 'ro' not in options:
                problems.append(f'{point} writable')
        elif point not in MOUNTS_RW and not point.startswith(('/proc', '/sys', '/dev')):
            problems.append(f'{point} mounted')
    return problems


def clear_caches():
    """Package caches and downloaded archives in the image (pip, uv, poetry) are removed before an actor starts."""
    removed = []
    for pattern in CACHES:
        for path in glob.glob(pattern):
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)
    return removed


class Failed(Exception):
    """An admission check failed; the message is the recorded reason."""


def git(*args, cwd, check=True):
    result = subprocess.run(['git', *args], cwd=cwd, capture_output=True, text=True, env=GIT_ENV)
    if check and result.returncode:
        raise Failed(f'git {args[0]} failed: {result.stderr.strip()[-300:]}')
    return result.stdout.strip()


def detect(base_commit):
    """The image's test interpreter and repository directory."""
    pythons = ['/opt/miniconda3/envs/testbed/bin/python', '/opt/conda/envs/testbed/bin/python']
    for directory in os.environ.get('PATH', '').split(':'):
        if directory and not directory.startswith('/opt/adk'):
            pythons += [os.path.join(directory, 'python3'), os.path.join(directory, 'python')]
    python = None
    for candidate in pythons:
        if os.path.isfile(candidate) and os.access(candidate, os.X_OK) and subprocess.run(
                [candidate, '-c', 'import pytest, venv'], capture_output=True, timeout=120).returncode == 0:
            python = os.path.realpath(candidate) if candidate.startswith('/usr/') else candidate
            break
    if python is None:
        raise Failed('no_python_with_pytest')
    repos = [os.environ.get('OPD_IMAGE_WORKDIR') or '', '/testbed', os.getcwd()]
    repos += sorted(str(p.parent) for p in Path('/').glob('*/.git'))
    repo = next((r for r in repos if r and r != '/' and os.path.isdir(os.path.join(r, '.git'))), None)
    if repo is None:
        raise Failed('no_repository_in_image')
    if subprocess.run(['git', 'cat-file', '-e', base_commit + '^{commit}'], cwd=repo, env=GIT_ENV,
                      capture_output=True).returncode:
        raise Failed('base_commit_missing_in_image')
    version = subprocess.run([python, '-c', 'import sys; print("%d.%d.%d" % sys.version_info[:3])'],
                             capture_output=True, text=True).stdout.strip()
    return dict(python=python, repo=repo, python_version=version, head=git('rev-parse', 'HEAD', cwd=repo))


def snapshot(repo, sha, destination, patches=(), statement=''):
    """Official layout: work tree at `sha`, .git with only its ancestry on `main`, Agent identity. Also returns
    the fix's distinctive lines (added lines absent from the base tree) and the packages the gold patch changes."""
    with tempfile.TemporaryDirectory() as temporary:
        ws = Path(temporary) / 'ws'
        ws.mkdir()
        git('init', '--quiet', cwd=ws)
        git('symbolic-ref', 'HEAD', 'refs/heads/main', cwd=ws)
        # Built images (build_env.py) carry a shallow checkout: the snapshot then has the base commit only.
        depth = ['--depth', '1'] if Path(repo, '.git/shallow').exists() else []
        git('-c', 'uploadpack.allowAnySHA1InWant=true', 'fetch', '--quiet', '--no-tags', *depth, f'file://{repo}' if depth else repo, sha, cwd=ws)
        git('reset', '--quiet', '--hard', sha, cwd=ws)
        git('config', 'user.email', 'agent@eval', cwd=ws)
        git('config', 'user.name', 'Agent', cwd=ws)
        (ws / '.git/FETCH_HEAD').unlink(missing_ok=True)
        git('reflog', 'expire', '--expire=now', '--all', cwd=ws)
        git('gc', '--quiet', '--prune=now', cwd=ws)
        if git('rev-parse', 'HEAD', cwd=ws) != sha or git('status', '--porcelain', cwd=ws):
            raise Failed('snapshot_not_clean')
        refs = git('for-each-ref', '--format=%(refname)', cwd=ws).split()
        if refs != ['refs/heads/main']:
            raise Failed(f'snapshot_refs {refs}')
        problems = git_check(ws, sha)
        if problems:
            raise Failed('git_history_beyond_base: ' + ', '.join(problems))
        commits = int(git('rev-list', '--count', 'HEAD', cwd=ws))
        lines = fix_lines(patches)
        files = [os.path.join(d, n) for d, _, names in tree(ws, {str(ws / '.git')}) for n in names]
        in_base = set().union(*grep([f for f in files if os.path.isfile(f) and not os.path.islink(f)],
                                    lines).values())
        distinctive = [line for line in lines if line not in in_base and line not in statement]
        tops = package_tops(ws, patch_paths(patches[0]) if patches else [])
        with tarfile.open(destination, 'w:gz', compresslevel=6) as tar:
            tar.add(ws, arcname='.')
    return dict(commits=commits, snapshot_bytes=destination.stat().st_size), distinctive, tops


def prepare(python, repo):
    purelib = subprocess.check_output(
        [python, '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()
    repo = repo.rstrip('/')
    paths = json.loads(subprocess.check_output(
        [python, '-c', 'import json, sys; print(json.dumps(sys.path))'], text=True, cwd='/',
        env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}).strip().splitlines()[-1])
    under = [p for p in paths if p == repo or p.startswith(repo + '/')]
    hook = (HERE / 'workspace_hook.py').read_text().replace('__OPD_REPO_PATHS__', repr(under))
    hook = hook.replace('__OPD_REPO__', repo)
    Path(purelib, 'opd_workspace_hook.py').write_text(hook)
    # Package metadata of editable installs (R/*.egg-info) stays readable: console scripts and entry points
    # resolve through it, and R itself becomes private below.
    metadata = Path('/opt/opd_repo_metadata')
    metadata.mkdir(exist_ok=True)
    for path in under:
        for info in [*Path(path).glob('*.egg-info'), *Path(path).glob('*.dist-info')]:
            if info.is_dir() and not (metadata / info.name).exists():
                shutil.copytree(info, metadata / info.name)
    os.system(f'chmod -R a+rX {metadata}')
    Path(purelib, 'zzzz_opd_workspace.pth').write_text(f'import opd_workspace_hook\n{metadata}\n')
    shutil.rmtree(os.path.join(repo, '.git'), ignore_errors=True)
    clear_caches()
    if not os.path.realpath(python).startswith(repo.rstrip('/') + '/'):
        os.chmod(repo, 0o700)
    for name in PRIVATE:  # The bundle is mounted read-only; it was made private when it was built.
        if (SITE / name).stat().st_mode & 0o077:
            raise Failed(f'runtime bundle exposes {name}')
    subprocess.run(['git', 'config', '--system', '--add', 'safe.directory', '*'], check=True)


def serve():
    """single_gpu_runtime.py for a task image: the same container setup, then the same server loop."""
    blocked, why = network_blocked()
    if not blocked:
        raise SystemExit(f'actor has network access ({why}); refusing to serve')
    prepare(os.environ['OPD_TASK_PYTHON'], os.environ['OPD_TASK_REPO'])
    os.umask(0o022)
    os.chmod('/private-input', 0o700)
    os.chmod(WORK, 0o711)
    (WORK / 'tmp').mkdir(exist_ok=True)
    os.chmod(WORK / 'tmp', 0o711)
    (WORK / 'episodes').mkdir(exist_ok=True)
    os.chown(WORK / 'episodes', 0, WORK.stat().st_gid)
    os.chmod(WORK / 'episodes', 0o770)
    sys.path.insert(0, '/reproduction')
    import runtime
    runtime.setup_environment()
    runtime.serve(json.loads((WORK / 'config.json').read_text()))


def junit_status(xml, required):
    """{required test: passed/failed/missing} from a JUnit report, with the verifier's own name matching."""
    import xml.etree.ElementTree as ET
    from swegemma.harness.verification import _node_matches_requirement
    passed, other = set(), set()
    for case in ET.fromstring(xml).iter('testcase') if xml else []:
        name, classname = case.attrib.get('name', ''), case.attrib.get('classname', '')
        names = {name, name.split('[', 1)[0]}
        if classname:
            names |= {f'{classname}::{name}', f'{classname}.{name}', classname.replace('.', '/') + f'.py::{name}'}
        ok = all(case.find(tag) is None for tag in ('failure', 'error', 'skipped'))
        (passed if ok else other).update(names)
    status = {}
    for test in required:
        short = test.split('::')[-1]
        base = short.split('[', 1)[0]
        match = lambda names: any(_node_matches_requirement(n, test, short, base) for n in names)
        status[test] = 'failed' if match(other) else 'passed' if match(passed) else 'missing'
    return status


def reason_from(result):
    text = (result.test_output or '') + '\n' + (result.error or '')
    for marker, reason in (('ModuleNotFoundError', 'missing_module'), ('ImportError', 'import_error'),
                           ('Failed to apply', 'patch_does_not_apply'), ('Interrupted: ', 'collection_error'),
                           ('timed out', 'test_timeout'), ('Required test node did not pass', 'required_test_not_passed'),
                           ('failures/errors recorded', 'other_test_failures'), ('No passing tests', 'no_passing_tests')):
        if marker in text:
            return reason
    return 'unresolved'


def validate(instance, out, timeout):
    sys.path.insert(0, '/reproduction')
    data = Path('/private-input/data')
    task_row = next(json.loads(l) for l in (data / 'tasks.jsonl').open() if json.loads(l)['instance_id'] == instance)
    tests = next(json.loads(l) for l in (data / 'grader/tests.jsonl').open() if json.loads(l)['instance_id'] == instance)
    result = dict(instance_id=instance, ok=False, checks={})
    began = time.monotonic()
    try:
        found = detect(task_row['base_commit'])
        result.update(task_python=found['python'], repo_dir=found['repo'], python_version=found['python_version'],
                      image_head_is_base=found['head'] == task_row['base_commit'])
        snapshots = out / 'snapshots'
        snapshots.mkdir(exist_ok=True)
        made, distinctive, tops = snapshot(found['repo'], task_row['base_commit'], snapshots / f'{instance}.tgz',
                                           (task_row['patch'], task_row.get('test_patch') or ''),
                                           task_row.get('problem_statement') or '')
        result.update(made)
        problems = mounts()
        if problems:
            raise Failed('mounts: ' + '; '.join(problems))
        prepare(found['python'], found['repo'])
        # Grader-side scan of the container outside the workspace, after prepare (caches cleared, .git removed).
        scan = leak_scan('/', distinctive, set(tops), set(tops) | {task_row['repo'].split('/')[-1]},
                         set(SCAN_SKIP), repo=found['repo'].rstrip('/'))
        result['leak_scan'] = scan
        if scan['copies']:
            raise Failed('own_package_copy: ' + ', '.join(scan['copies'][:3]))
        if scan['fix_hits']:
            raise Failed('fix_text_outside_workspace: ' + ', '.join(sorted(scan['fix_hits'])[:3]))
        os.chmod('/private-input', 0o700)  # As in serve(): gold inputs are root-only.
        os.environ['OPD_TASK_PYTHON'] = found['python']
        import opd_sandbox_hook  # In the bundle's site-packages (bundle.py).
        opd_sandbox_hook.install()
        import runtime
        runtime.setup_environment()
        from readonly_inputs import install
        install(data, data / 'wheels')
        from swegemma.config import EvalConfig
        from swegemma.evaluate import resolve_task_snapshot_paths
        from swegemma.harness.container_setup import extract_snapshot
        from swegemma.harness.verification import verify_task
        from swegemma.models import load_tasks, extract_test_files_from_patch
        from swegemma.sandbox import subprocess as sandbox
        if getattr(sandbox, 'OPD_TASK_PYTHON', None) != found['python']:
            raise Failed('sandbox_hook_not_active')
        config = EvalConfig(tasks_path=data / 'tasks.jsonl', snapshots_dir=snapshots, results_dir=out / 'official',
                            submission_dir=out, models=None, sandbox='subprocess', wheels_dir=data / 'wheels',
                            timeout_seconds=timeout, verification_timeout_seconds=timeout, max_time_minutes=60,
                            max_tool_calls=100, max_turns=500)
        task = next(t for t in load_tasks(data / 'tasks.jsonl') if t.instance_id == instance)
        result['checks']['actor'] = actor_check(sandbox, extract_snapshot, snapshots / f'{instance}.tgz', task_row)
        if not result['checks']['actor']['ok']:
            raise Failed('actor_check_failed: ' + result['checks']['actor']['reason'])
        files = extract_test_files_from_patch(task.test_patch)
        in_files = lambda test: '::' not in test or test.split('::')[0] in files
        f2p = [t for t in tests['FAIL_TO_PASS'] if in_files(t)]
        p2p = [t for t in tests['PASS_TO_PASS'] if in_files(t)]
        result.update(test_files=files, f2p_in_files=len(f2p), f2p_outside_files=len(tests['FAIL_TO_PASS']) - len(f2p),
                      p2p_in_files=len(p2p), p2p_outside_files=len(tests['PASS_TO_PASS']) - len(p2p))
        snapshot_path, base, patch = resolve_task_snapshot_paths(config.snapshots_dir, instance, task.repo)

        async def grade(name, text):
            manager = sandbox.SubprocessManager(base_dir=out / 'tmp' / name)
            reports = []
            stop = manager.stop

            def keep_report(sandbox_id):
                paths = manager.sandboxes.get(sandbox_id) or {}
                for report in glob.glob(str(paths.get('tmp', '/nonexistent')) + '/_swegemma_junit_*.xml'):
                    reports.append(Path(report).read_text(errors='replace'))
                return stop(sandbox_id)
            manager.stop = keep_report
            started = time.monotonic()
            verdict = await verify_task(manager, config, task, snapshot_path, base_snapshot_path=base,
                                        patch_path=patch, agent_patch=text, start_time=time.perf_counter())
            seconds = time.monotonic() - started
            (out / f'{name}.log').write_text(verdict.test_output or '')
            xml = reports[-1] if reports else ''
            status = junit_status(xml, f2p + p2p)
            return verdict, seconds, status

        control, control_seconds, control_status = asyncio.run(grade('control', NOOP))
        passing = [t for t in f2p if control_status.get(t) == 'passed']
        result['checks']['control'] = dict(resolved=control.resolved, seconds=round(control_seconds, 1),
                                           f2p_passing=len(passing), error=(control.error or '')[:300])
        if control.resolved or passing:
            raise Failed('fail_to_pass_passes_without_fix' if passing else 'control_resolves')
        gold, gold_seconds, gold_status = asyncio.run(grade('reference', task.patch))
        result['test_seconds'] = round(gold_seconds, 1)
        missed = [t for t in f2p if gold_status.get(t) != 'passed']
        p2p_missed = [t for t in p2p if gold_status.get(t) != 'passed']
        result['checks']['reference'] = dict(resolved=gold.resolved, seconds=round(gold_seconds, 1),
                                             error=(gold.error or '')[:300], f2p_not_passed=missed[:10],
                                             p2p_not_passed=p2p_missed[:10])
        if not gold.resolved:
            raise Failed('reference_unresolved: ' + reason_from(gold))
        if missed:
            raise Failed('reference_misses_fail_to_pass')
        result['ok'], result['reason'] = True, None
    except Failed as error:
        result['reason'] = str(error)
    except Exception as error:  # noqa: BLE001 - recorded as the reason
        result['reason'] = f'validator_error: {type(error).__name__}: {str(error)[:300]}'
    result['seconds'] = round(time.monotonic() - began, 1)
    (out / 'result.json').write_text(json.dumps(result, indent=1, default=str))
    shutil.rmtree(out / 'tmp', ignore_errors=True)
    for path in [out, *out.rglob('*')]:
        os.chown(path, int(os.environ.get('OPD_HOST_UID', '1000')), int(os.environ.get('OPD_HOST_GID', '1000')))


ACTOR_PROBE = r'''
import json, os, subprocess, sys
paths = json.loads(sys.argv[1])
found = {}
for path in paths:
    parts = path[:-3].split('/')
    if parts[-1] == '__init__':
        parts = parts[:-1]
    for k in range(len(parts)):
        top = '/'.join(parts[:k + 1])
        if not (os.path.isfile(os.path.join(top, '__init__.py')) or os.path.isfile(top + '.py')):
            continue  # Only names whose top level is a package or module of this checkout.
        name = '.'.join(parts[k:])
        # Each import in its own process: a module that exits or crashes the interpreter cannot hide the result.
        try:
            done = subprocess.run([sys.executable, '-c', 'import sys; m = __import__(sys.argv[1], fromlist=["_"]); '
                                   'print(getattr(m, "__file__", None))', name], capture_output=True, text=True,
                                  timeout=120)
        except subprocess.TimeoutExpired:
            found[path] = 'error: import timed out'
            continue
        if done.returncode:
            found[path] = 'error: exit %d: %s' % (done.returncode, (done.stderr or done.stdout).strip()[-200:])
            continue
        found[path] = done.stdout.strip().splitlines()[-1] if done.stdout.strip() else None
        break
print(json.dumps(dict(python=sys.executable, version=sys.version.split()[0], imports=found)))
'''


def actor_check(sandbox, extract_snapshot, snapshot_path, task_row):
    """(a) The acting UID gets a working shell in the task environment and cannot read gold inputs."""
    manager = sandbox.SubprocessManager(base_dir=Path('/kaggle/working/tmp/actor-check'))
    sandbox_id = manager.start()
    execute = sandbox.execute_subprocess_command
    try:
        extract_snapshot(manager, sandbox_id, snapshot_path)
        paths = manager.sandboxes[sandbox_id]
        uid = 20000 + os.getpid()
        for directory, dirs, files in os.walk(paths['root']):
            os.chown(directory, uid, uid)
            for name in dirs + files:
                os.lchown(os.path.join(directory, name), uid, uid)

        def guarded(command, **kwargs):
            return execute(command=['setpriv', '--reuid', str(uid), '--regid', str(uid), '--clear-groups',
                                    '--bounding-set=-all', '--inh-caps=-all', '--no-new-privs', *command], **kwargs)
        sandbox.execute_subprocess_command = guarded
        for label, command in (('gold_inputs_readable', 'test ! -r /private-input/data/tasks.jsonl'),
                               ('verifier_readable', 'test ! -r ' + str(SITE / 'swegemma/harness/verification.py')),
                               ('workspace_not_writable', 'touch opd_probe && rm opd_probe'),
                               ('network_reachable', '! getent hosts pypi.org github.com && '
                                '! timeout 5 bash -c "</dev/tcp/151.101.0.223/443" 2>/dev/null && '
                                '! timeout 5 bash -c "</dev/tcp/140.82.112.3/443" 2>/dev/null')):
            probe = manager.exec(sandbox_id, command)
            if probe.exit_code:
                return dict(ok=False, reason=label, output=(probe.stdout + probe.stderr)[-400:])
        isolation = manager.exec(sandbox_id, 'git status --porcelain | wc -l')
        writable = manager.exec(sandbox_id, 'test -w "$(python3 -c \'import sysconfig; '
                                'print(sysconfig.get_paths()["purelib"])\')"').exit_code == 0
        code_paths = [p for p in (line[6:].strip() for line in task_row['patch'].splitlines()
                                  if line.startswith('+++ b/')) if p.endswith('.py')]
        (paths['tmp'] / 'opd_probe.py').write_text(ACTOR_PROBE)
        (paths['tmp'] / 'opd_probe.json').write_text(json.dumps(code_paths))
        probe = manager.exec(sandbox_id, 'python3 -m pytest --version >/dev/null 2>/tmp/opd_pytest.err '
                             '|| { rc=$?; tail -c 300 /tmp/opd_pytest.err; echo "pytest --version exit $rc"; exit 3; }; '
                             'python3 /tmp/opd_probe.py "$(cat /tmp/opd_probe.json)"')
        if probe.exit_code:
            return dict(ok=False, reason='python_or_pytest', exit_code=probe.exit_code,
                        output=(probe.stdout + probe.stderr)[-400:])
        info = json.loads(probe.stdout.strip().splitlines()[-1])
        workspace = str(paths['workspace'])
        outside = {p: f for p, f in info['imports'].items()
                   if f and not f.startswith('error:') and not os.path.realpath(f).startswith(os.path.realpath(workspace))}
        if outside:
            return dict(ok=False, reason='imports_outside_workspace', imports=outside)
        return dict(ok=True, python=info['python'], version=info['version'], imports=info['imports'],
                    changed_files=int(isolation.stdout.strip() or 0), environment_writable_in_own_layer=writable)
    finally:
        sandbox.execute_subprocess_command = execute
        manager.stop(sandbox_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('serve', 'validate', 'netcheck'))
    parser.add_argument('--instance')
    parser.add_argument('--out', type=Path, default=Path('/out'))
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    if args.mode == 'serve':
        serve()
    elif args.mode == 'netcheck':  # Exit status 0 only when the container has no network beyond its own.
        blocked, why = network_blocked()
        print(json.dumps(dict(blocked=blocked, reason=why)))
        sys.exit(0 if blocked else 1)
    else:
        validate(args.instance, args.out, args.timeout)


if __name__ == '__main__':
    main()
