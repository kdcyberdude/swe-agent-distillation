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


def snapshot(repo, sha, destination):
    """Official layout: work tree at `sha`, .git with only its ancestry on `main`, Agent identity."""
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
        commits = int(git('rev-list', '--count', 'HEAD', cwd=ws))
        with tarfile.open(destination, 'w:gz', compresslevel=6) as tar:
            tar.add(ws, arcname='.')
    return dict(commits=commits, snapshot_bytes=destination.stat().st_size)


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
    if not os.path.realpath(python).startswith(repo.rstrip('/') + '/'):
        os.chmod(repo, 0o700)
    for name in PRIVATE:  # The bundle is mounted read-only; it was made private when it was built.
        if (SITE / name).stat().st_mode & 0o077:
            raise Failed(f'runtime bundle exposes {name}')
    subprocess.run(['git', 'config', '--system', '--add', 'safe.directory', '*'], check=True)


def serve():
    """single_gpu_runtime.py for a task image: the same container setup, then the same server loop."""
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
        result.update(snapshot(found['repo'], task_row['base_commit'], snapshots / f'{instance}.tgz'))
        prepare(found['python'], found['repo'])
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
                               ('workspace_not_writable', 'touch opd_probe && rm opd_probe')):
            probe = manager.exec(sandbox_id, command)
            if probe.exit_code:
                return dict(ok=False, reason=label, output=(probe.stdout + probe.stderr)[-400:])
        isolation = manager.exec(sandbox_id, 'git status --porcelain | wc -l')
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
                    changed_files=int(isolation.stdout.strip() or 0))
    finally:
        sandbox.execute_subprocess_command = execute
        manager.stop(sandbox_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=('serve', 'validate'))
    parser.add_argument('--instance')
    parser.add_argument('--out', type=Path, default=Path('/out'))
    parser.add_argument('--timeout', type=int, default=300)
    args = parser.parse_args()
    if args.mode == 'serve':
        serve()
    else:
        validate(args.instance, args.out, args.timeout)


if __name__ == '__main__':
    main()
