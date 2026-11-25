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
import shlex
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
CACHES = ('/root/.cache', '/home/*/.cache', '/tmp/pip-*', '/root/.pip', '/root/.npm')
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
    # A copy of the fixed code holds several of the fix's lines; a few shared lines (a test name, common idioms such
    # as `def __contains__(self, key: object) -> bool:`) in an unrelated file are not a leak. A file needs a quarter
    # of the fix's distinctive lines, at least two and at most five (a fix with one line counts every file holding it).
    need = min(len(lines), max(2, min(5, -(-len(lines) // 4))))
    hits = {f: sorted(found) for f, found in grep(files, lines).items() if len(found) >= need}
    return dict(lines=len(lines), tops=sorted(tops), dists=sorted(dists), files_scanned=len(files),
                copies=sorted(copies)[:20],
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
    # VOLUME paths the image declares get an anonymous volume holding the image's own content (removed with the
    # container): not a host mount.
    declared = {path for volume in json.loads(os.environ.get('OPD_IMAGE_VOLUMES') or '[]')
                for path in (volume, os.path.realpath(volume))}  # /var/run/x is mounted at /run/x.
    for line in Path('/proc/self/mountinfo').read_text().splitlines():
        fields = line.split()
        point, options = fields[4], fields[5].split(',')
        fstype = fields[fields.index('-') + 1]
        if fstype in ('overlay', 'proc', 'sysfs', 'tmpfs', 'devpts', 'mqueue', 'cgroup', 'cgroup2', 'shm'):
            continue
        if point in MOUNTS_RO:
            if 'ro' not in options:
                problems.append(f'{point} writable')
        elif point not in MOUNTS_RW and point not in declared and not point.startswith(('/proc', '/sys', '/dev')):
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
    workdirs = [d for d in (os.environ.get('OPD_IMAGE_WORKDIR') or '', '/testbed') if d]
    pythons = [os.path.join(d, venv, 'bin', name) for d in workdirs for venv in ('.venv', 'venv', '.env')
               for name in ('python3', 'python')]
    for directory in os.environ.get('PATH', '').split(':'):
        if directory and not directory.startswith('/opt/adk') and directory not in ('/opt/conda/bin',
                                                                                    '/opt/miniconda3/bin'):
            pythons += [os.path.join(directory, 'python3'), os.path.join(directory, 'python')]
    pythons += ['/opt/miniconda3/envs/testbed/bin/python', '/opt/conda/envs/testbed/bin/python',
                '/opt/conda/bin/python', '/opt/miniconda3/bin/python', '/usr/local/bin/python3', '/usr/bin/python3']
    # found: venv + pytest (the competition grader's interpreters); venv_only: Python 3 without pytest (the actor
    # works, only the dataset's own check can grade); legacy: runs but has no venv (Python 2: no actor).
    found, venv_only, legacy, seen = [], [], [], set()
    for candidate in pythons:
        if not (os.path.isfile(candidate) and os.access(candidate, os.X_OK)) or os.path.realpath(candidate) in seen:
            continue
        code = subprocess.run([candidate, '-c', 'import venv\ntry:\n    import pytest\nexcept ImportError:\n'
                               '    raise SystemExit(3)'], capture_output=True, cwd='/', timeout=120).returncode
        name = os.path.realpath(candidate) if candidate.startswith('/usr/') else candidate
        if code in (0, 3):
            seen.add(os.path.realpath(candidate))
            (found if code == 0 else venv_only).append(name)
        elif subprocess.run([candidate, '-c', 'pass'], capture_output=True, cwd='/', timeout=120).returncode == 0:
            seen.add(os.path.realpath(candidate))
            legacy.append(name)
    if not found and not venv_only:
        raise Failed('actor_unsupported: no Python 3 with venv' if legacy else 'no_python_with_pytest')
    python = (found or venv_only)[0]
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
    return dict(python=python, pythons=found, venv_only=venv_only, legacy=legacy, repo=repo, python_version=version,
                head=git('rev-parse', 'HEAD', cwd=repo))


def imports(python, tops):
    return subprocess.run([python, '-c', 'import ' + ', '.join(tops)], capture_output=True, cwd='/',
                          timeout=120).returncode == 0


def task_environment(found, tops):
    """(python, has_pytest). With a pytest interpreter, as before (choose_python). Without one, the environment
    the dataset's harness activates (conda `testbed`) when the image has it, else the Python 3 interpreter that
    imports the task's own package; when that environment is a Python without venv (Python 2), the actor cannot
    run there (actor_unsupported)."""
    if found['pythons']:
        return choose_python(found['pythons'], tops), True
    testbed = [p for p in found['venv_only'] + found['legacy'] if '/envs/testbed/' in p]
    if testbed:
        if testbed[0] in found['legacy']:
            raise Failed('actor_unsupported: the task environment (conda testbed) has no Python 3 with venv')
        return testbed[0], False
    usable = [p for p in found['venv_only'] if not tops or imports(p, tops)]
    if usable:
        return usable[0], False
    if tops and any(imports(p, tops) for p in found['legacy']):
        raise Failed('actor_unsupported: the task environment has no Python 3 with venv')
    raise Failed('no_python_with_pytest')


def choose_python(pythons, tops):
    """Of the interpreters with pytest, the first that imports the task's own package (the environment the
    image's build installed into)."""
    for python in pythons if len(pythons) > 1 and tops else []:
        if subprocess.run([python, '-c', 'import ' + ', '.join(tops)], capture_output=True, cwd='/',
                          timeout=120).returncode == 0:
            return python
    return pythons[0]


GENERATED_SKIP = {'.git', '__pycache__', '.pytest_cache', '.tox', '.nox', '.mypy_cache', '.ruff_cache', '.venv',
                  'venv', '.env', 'node_modules', '.hypothesis', '.cache', '.eggs'}


def generated(repo, sha, limit=300 * 2**20):
    """Untracked and ignored files of the image's checkout that its build made (compiled extensions, versions
    from setuptools_scm, generated parsers, egg-info, ...), when the checkout is at the base commit."""
    if subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=repo, env=GIT_ENV, capture_output=True,
                      text=True).stdout.strip() != sha:
        return []
    listing = subprocess.run(['git', 'status', '--porcelain', '-z', '--ignored', '--untracked-files=all'],
                             cwd=repo, env=GIT_ENV, capture_output=True).stdout.split(b'\0')
    found, total = [], 0
    for entry in listing:
        if entry[:3] not in (b'?? ', b'!! '):
            continue
        path = os.fsdecode(entry[3:])
        parts = path.split('/')
        full = os.path.join(repo, path)
        if (set(parts) & GENERATED_SKIP or path.endswith(('.pyc', '.pyo')) or os.path.islink(full)
                or not os.path.isfile(full)):
            continue
        size = os.path.getsize(full)
        if size > 50 * 2**20 or total + size > limit:
            continue
        found.append(path)
        total += size
    return found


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
        # Files the build generated, present in the image's checkout but not in git: copied untracked and
        # excluded (.git/info/exclude), so they never enter a diff.
        extra = [p for p in generated(repo, sha) if not (ws / p).exists()]
        for path in extra:
            (ws / path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(os.path.join(repo, path), ws / path)
        if extra:
            with open(ws / '.git/info/exclude', 'a') as stream:
                stream.write('\n# generated by the environment build\n' + ''.join('/' + p + '\n' for p in extra))
            if git('status', '--porcelain', cwd=ws):
                raise Failed('snapshot_not_clean_after_generated_files')
        files = [os.path.join(d, n) for d, _, names in tree(ws, {str(ws / '.git')}) for n in names]
        in_base = set().union(*grep([f for f in files if os.path.isfile(f) and not os.path.islink(f)],
                                    lines).values())
        distinctive = [line for line in lines if line not in in_base and line not in statement]
        tops = package_tops(ws, patch_paths(patches[0]) if patches else [])
        with tarfile.open(destination, 'w:gz', compresslevel=6) as tar:
            tar.add(ws, arcname='.')
    return (dict(commits=commits, snapshot_bytes=destination.stat().st_size, generated_files=len(extra)),
            distinctive, tops)


PACKAGE_CACHES = ('/opt/*/pkgs', '/usr/lib/python*/ensurepip/_bundled', '/usr/local/lib/python*/ensurepip/_bundled',
                  '/opt/*/lib/python*/ensurepip/_bundled', '/opt/*/envs/*/lib/python*/ensurepip/_bundled')


def sanitize(python, repo, tops, dists=()):
    """Copies of the task's own package outside the workspace that an install made: in the task's interpreter
    a non-editable install is replaced by a path entry to the checkout (mapped to the workspace by the hook);
    in other interpreters the copy is removed, as are its archives in conda's package cache and in ensurepip
    (the sandbox venv is made without pip). Returns what changed."""
    changed = []
    names = {normalized(d) for d in dists if d}
    for cache in [c for pattern in PACKAGE_CACHES for c in glob.glob(pattern)
                  if not any(c == skip or c.startswith(skip + '/') for skip in SCAN_SKIP)]:
        for name in os.listdir(cache):
            if any(re.match(re.escape(d) + r'_\d', normalized(name)) for d in names):
                path = os.path.join(cache, name)
                shutil.rmtree(path) if os.path.isdir(path) and not os.path.islink(path) else os.unlink(path)
                changed.append(path)
    if not tops:
        return changed
    paths = json.loads(subprocess.check_output([python, '-c', 'import json, sysconfig; print(json.dumps(sorted('
                                                '{sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]})))'],
                                               text=True).strip().splitlines()[-1])
    sites = set(glob.glob('/opt/*/lib/python*/site-packages') + glob.glob('/opt/*/envs/*/lib/python*/site-packages')
                + glob.glob('/usr/lib/python*/*-packages') + glob.glob('/usr/local/lib/python*/*-packages')
                + glob.glob('/root/.local/lib/python*/site-packages')) | set(paths)
    repo = repo.rstrip('/')
    for site in sorted(sites):
        if any(site == skip or site.startswith(skip + '/') for skip in SCAN_SKIP):
            continue  # The runtime bundle (read-only, never the task's) and mounts.
        for top in tops:
            if site not in paths:  # Vendored copies (pip/_vendor/rich) in interpreters the task does not use.
                for vendored in [v for d in SITE_DIRS[2:] for v in glob.glob(os.path.join(site, '*', d, top))]:
                    shutil.rmtree(vendored, ignore_errors=True)
                    changed.append(vendored)
            copy = Path(site, top)
            module = Path(site, top + '.py')
            if not ((copy / '__init__.py').is_file() or module.is_file()) or str(copy).startswith(repo + '/'):
                continue
            changed.append(str(copy if (copy / '__init__.py').is_file() else module))
            shutil.rmtree(copy, ignore_errors=True)
            module.unlink(missing_ok=True)
            if site in paths:
                source = next((d for d in (repo, repo + '/src', repo + '/lib') if os.path.isfile(
                    os.path.join(d, top, '__init__.py')) or os.path.isfile(os.path.join(d, top + '.py'))), repo)
                Path(site, f'opd_own_{top}.pth').write_text(source + '\n')
    return changed


def prepare(python, repo, tops=(), dists=()):
    changed = sanitize(python, repo, tops, dists)
    purelib = subprocess.check_output(
        [python, '-c', 'import sysconfig; print(sysconfig.get_paths()["purelib"])'], text=True).strip()
    repo = repo.rstrip('/')
    paths = json.loads(subprocess.check_output(
        [python, '-c', 'import json, sys; print(json.dumps(sys.path))'], text=True, cwd='/',
        env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'}).strip().splitlines()[-1])
    inside = next((p for p in (python, os.path.realpath(python)) if p.startswith(repo + '/')), None)
    venv = inside[len(repo) + 1:].split('/')[0] if inside else None  # The repository's own venv (REPO/.venv).
    keep = os.path.join(repo, venv) if venv else ''
    under = [p for p in paths if (p == repo or p.startswith(repo + '/')) and not (keep and p.startswith(keep + '/'))]
    hook = (HERE / 'workspace_hook.py').read_text().replace('__OPD_REPO_PATHS__', repr(under))
    hook = hook.replace('__OPD_REPO__', repo).replace('__OPD_KEEP__', keep)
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
    prepare.sanitized = changed
    shutil.rmtree(os.path.join(repo, '.git'), ignore_errors=True)
    clear_caches()
    if venv is None:
        os.chmod(repo, 0o700)
    else:  # The interpreter is the repository's own venv: only that venv stays reachable.
        os.chmod(repo, 0o711)
        # Its base Python can live under a private home (uv's /root/.local/share/uv/python): that installation
        # becomes readable and its parents traversable (x only), nothing else there.
        home = Path(os.path.realpath(python)).parent.parent
        hidden = [p for p in home.parents if not p.stat().st_mode & 0o001]
        if not str(home).startswith(repo + '/') and (hidden or (home.stat().st_mode & 0o005) != 0o005):
            os.system(f'chmod -R a+rX {shlex.quote(str(home))}')  # Only a private one (no copy-up of /usr).
            for parent in hidden:
                if not parent.stat().st_mode & 0o001:
                    os.chmod(parent, parent.stat().st_mode | 0o001)
        for entry in os.listdir(repo):
            if entry != venv and not os.path.islink(os.path.join(repo, entry)):
                os.chmod(os.path.join(repo, entry), 0o700)
    for name in PRIVATE:  # The bundle is mounted read-only; it was made private when it was built.
        if (SITE / name).stat().st_mode & 0o077:
            raise Failed(f'runtime bundle exposes {name}')
    subprocess.run(['git', 'config', '--system', '--add', 'safe.directory', '*'], check=True)


def current_sandbox_hook():
    """This task_env's sandbox hook replaces the runtime bundle's copy (installed by its .pth at startup), which
    can be older than the task_env the run mounts."""
    sys.meta_path[:] = [f for f in sys.meta_path if type(f).__module__ != 'opd_sandbox_hook']
    sys.path.insert(0, str(HERE))
    import sandbox_hook
    sys.path.remove(str(HERE))
    sandbox_hook.install()


def serve():
    """single_gpu_runtime.py for a task image: the same container setup, then the same server loop."""
    blocked, why = network_blocked()
    if not blocked:
        raise SystemExit(f'actor has network access ({why}); refusing to serve')
    current_sandbox_hook()
    prepare(os.environ['OPD_TASK_PYTHON'], os.environ['OPD_TASK_REPO'],
            json.loads(os.environ.get('OPD_OWN_TOPS') or '[]'), json.loads(os.environ.get('OPD_OWN_DISTS') or '[]'))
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


def junit_failed(xml):
    """Test ids that failed, errored or were skipped in a JUnit report."""
    import xml.etree.ElementTree as ET
    failed = []
    for case in ET.fromstring(xml).iter('testcase') if xml else []:
        if any(case.find(tag) is not None for tag in ('failure', 'error')):
            parts = [p for p in case.attrib.get('classname', '').split('.') if p]
            cut = next((i for i, p in enumerate(parts) if p[:1].isupper()), len(parts))  # A test class.
            path = '/'.join(parts[:cut]) + '.py' if cut else ''
            failed.append('::'.join([p for p in (path, *parts[cut:]) if p] + [case.attrib.get('name', '')]))
    return failed


def reason_from(result):
    text = (result.test_output or '') + '\n' + (result.error or '')
    for marker, reason in (('ModuleNotFoundError', 'missing_module'), ('ImportError', 'import_error'),
                           ('Failed to apply', 'patch_does_not_apply'), ('Interrupted: ', 'collection_error'),
                           ('timed out', 'test_timeout'), ('Required test node did not pass', 'required_test_not_passed'),
                           ('failures/errors recorded', 'other_test_failures'), ('No passing tests', 'no_passing_tests')):
        if marker in text:
            return reason
    return 'unresolved'


COMPETITION_CMD = ('python3 -s -m pytest {files} -p no:anyio -o timeout=0 -o python_classes="Test* *Test" -q '
                   '(competition verifier: harness pytest.ini, whole test files, exit code 0)')
STATUSES = ('FAILED', 'PASSED', 'SKIPPED', 'ERROR', 'XFAIL')  # SWE-bench TestStatus
ESCAPES = str.maketrans('', '', ''.join(chr(c) for c in range(1, 32)))
# SWE-rebench-V2 scripts/eval.py _normalize_test_name: timing suffixes are not part of a test's name.
TIMING = [re.compile(r'\s*\[\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\]\s*$', re.I),
          re.compile(r'\s+in\s+\d+(?:\.\d+)?\s+(?:msec|sec)\b', re.I),
          re.compile(r'\s*\(\s*\d+(?:\.\d+)?\s*(?:ms|s)\s*\)\s*$', re.I)]


def test_name(name):
    for pattern in TIMING:
        name = pattern.sub('', name)
    return name.strip()


def parse_log_pytest(log, v2=False):
    """SWE-bench-fork parse_log_pytest (v2=True: parse_log_pytest_v2, ANSI codes stripped, old-style lines)."""
    found = {}
    for line in log.split('\n'):
        if v2:
            line = re.sub(r'\[(\d+)m', '', line).translate(ESCAPES)
        if line.startswith(STATUSES):
            if line.startswith('FAILED'):
                line = line.replace(' - ', ' ')
            parts = line.split()
            if len(parts) > 1:
                found[test_name(parts[1])] = parts[0]
        elif v2 and line.endswith(STATUSES):
            parts = line.split()
            if len(parts) >= 2:
                found[test_name(parts[0])] = parts[1]
    return found


def eval_script_applies_gold(script, patch):
    """An OpenSWE eval_script that applies the reference fix itself (its own heredoc diff of a gold file)."""
    return any(f'diff --git a/{path} b/{path}' in script for path in patch_paths(patch))


def dataset_script(procedure, ws, gold, test_patch, fixed):
    """The official test procedure as a bash script run in workspace copy `ws` (the image's repository path is
    mapped to it by the workspace hook): SWE-bench-fork eval script, SWE-rebench-V2 eval.py, OpenSWE eval_script."""
    apply = (f'git apply -v {gold} || patch --batch --fuzz=5 -p1 -i {gold} || {{ echo OPD_GOLD_APPLY_FAILED; exit 97; }}\n'
             if fixed else '')
    if procedure['kind'] == 'openswe':
        script = re.sub(r'/testbed(?=[/\s\'";]|$)', ws, procedure['eval_script'], flags=re.M)
        section = script.split('>>>>> Start Test Output')[-1].split('>>>>> End Test Output')[0].splitlines()[1:]
        command = '; '.join(line.strip() for line in section
                            if line.strip() and not line.strip().startswith(('#', 'echo ', 'rc=$?')))
        return f'cd {ws}\n{apply}{script}\n', command
    if procedure['kind'] == 'v2':
        command = '\n'.join(procedure['test_cmd'])
        v2_apply = ('git apply -v --3way --recount --ignore-space-change --whitespace=nowarn ' + gold + '\n') if fixed else ''
        return (f'set -e\ncd {ws}\ngit reset --hard HEAD\n{v2_apply}git apply -v --3way --recount '
                f'--ignore-space-change --whitespace=nowarn {test_patch}\n{command}\n'), command
    files = re.findall(r'^diff --git a/(\S+) b/', Path(test_patch).read_text(), re.M)
    command = f"{procedure['test_cmd']} {' '.join(files)}"
    return (f'cd {ws}\n' + ''.join(c + '\n' for c in procedure.get('eval_commands') or []) + apply
            + f"git checkout HEAD {' '.join(files)}\ngit apply -v {test_patch}\n{command}\n"), command


def dataset_check(procedure, task_row, tests, python, snapshot_path, timeout):
    """The dataset's own official check, without network, in fresh copies of the snapshot (as root, grader side):
    rebench/SWE-Gym: the reference patch passes every FAIL_TO_PASS and PASS_TO_PASS test and the empty patch fails
    at least one FAIL_TO_PASS; OpenSWE: the eval_script exits 0 with the reference patch and non-zero without it,
    and must not apply the reference patch itself."""
    began = time.monotonic()
    out = dict(ok=False, reason=None, kind=procedure['kind'], dataset=procedure.get('dataset'))
    if procedure['kind'] == 'openswe' and eval_script_applies_gold(procedure['eval_script'], task_row['patch']):
        return dict(out, reason='eval_script_applies_gold', seconds=0, test_cmd=None)
    f2p = [test_name(t) for t in tests.get('FAIL_TO_PASS') or []]
    p2p = [test_name(t) for t in tests.get('PASS_TO_PASS') or []]
    if procedure['kind'] != 'openswe' and not f2p:
        return dict(out, reason='no_fail_to_pass', seconds=0, test_cmd=None)
    runs = {}
    with tempfile.TemporaryDirectory(prefix='opd_dataset_') as temporary:
        gold, test_patch = Path(temporary, 'gold.diff'), Path(temporary, 'test.diff')
        gold.write_text(task_row['patch'])
        test_patch.write_text(task_row.get('test_patch') or '')
        env = dict(os.environ, PATH=os.path.dirname(python) + ':' + os.environ.get('PATH', ''), HOME='/root',
                   GIT_CONFIG_COUNT='1', GIT_CONFIG_KEY_0='safe.directory', GIT_CONFIG_VALUE_0='*')
        for name in ('PYTHONSAFEPATH', 'PYTHONNOUSERSITE', 'VIRTUAL_ENV', 'PYTHONHOME'):
            env.pop(name, None)
        for kind in ('control', 'gold'):
            ws = Path(temporary, kind, 'workspace')
            ws.mkdir(parents=True)
            with tarfile.open(snapshot_path) as archive:
                archive.extractall(ws)
            script, command = dataset_script(procedure, str(ws), str(gold), str(test_patch), kind == 'gold')
            env['PYTHONPATH'] = str(ws)  # The workspace hook maps the image's repository to this copy.
            try:
                done = subprocess.run(['bash', '-c', script], capture_output=True, text=True, errors='replace',
                                      cwd=ws, env=env, timeout=timeout)
                log, code = done.stdout + done.stderr, done.returncode
            except subprocess.TimeoutExpired as error:
                log, code = str(error.stdout or '')[-4000:], 124
            runs[kind] = dict(exit_code=code, log=log)
            out['test_cmd'] = ' '.join(command.split())[:2000]
    out['seconds'] = round(time.monotonic() - began, 1)
    if 'OPD_GOLD_APPLY_FAILED' in runs['gold']['log']:
        return dict(out, reason='patch_does_not_apply')
    if any(r['exit_code'] == 124 for r in runs.values()):
        return dict(out, reason='dataset_test_timeout')
    if procedure['kind'] == 'openswe':
        codes = {k: re.findall(r'^OPENSWE_EXIT_CODE=(\d+)\s*$', r['log'], re.M) for k, r in runs.items()}
        out.update(gold_exit=codes['gold'][-1] if codes['gold'] else None,
                   control_exit=codes['control'][-1] if codes['control'] else None,
                   gold_tail=runs['gold']['log'][-600:])
        if out['gold_exit'] != '0':
            return dict(out, reason='dataset_reference_fails')
        if out['control_exit'] in (None, '0'):
            return dict(out, reason='dataset_control_passes')
        return dict(out, ok=True)
    v2 = procedure.get('log_parser') == 'parse_log_pytest_v2'
    passed = lambda status, t: status.get(t) in ('PASSED', 'XFAIL')
    gold_status, control_status = (parse_log_pytest(runs[k]['log'], v2) for k in ('gold', 'control'))
    f2p_failed = [t for t in f2p if not passed(gold_status, t)]
    p2p_failed = [t for t in p2p if not passed(gold_status, t)]
    out.update(f2p_failed=f2p_failed[:10], p2p_failed=p2p_failed[:10], parsed=len(gold_status),
               control_f2p_passing=sum(passed(control_status, t) for t in f2p), gold_tail=runs['gold']['log'][-600:])
    if f2p_failed or p2p_failed:
        return dict(out, reason='dataset_reference_fails')
    if all(passed(control_status, t) for t in f2p):
        return dict(out, reason='dataset_control_passes')
    return dict(out, ok=True)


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
        found['python'], has_pytest = task_environment(found, tops)
        result.update(has_pytest=has_pytest, python_without_pytest=found['venv_only'], python_without_venv=found['legacy'])
        result.update(task_python=found['python'], python_candidates=found['pythons'], python_version=subprocess.run(
            [found['python'], '-c', 'import sys; print("%d.%d.%d" % sys.version_info[:3])'], capture_output=True,
            text=True, cwd='/').stdout.strip())
        problems = mounts()
        if problems:
            raise Failed('mounts: ' + '; '.join(problems))
        # The environment is checked as published or built: nothing of the task's own package is removed here
        # (detection only; an installed copy outside the workspace skips the task in the scan below).
        prepare(found['python'], found['repo'])
        result['sanitized'] = prepare.sanitized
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
        current_sandbox_hook()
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
        if getattr(sandbox, 'OPD_TASK_PYTHON', None) != found['python'] or getattr(sandbox, 'OPD_HOOK_VERSION', 1) < 2:
            raise Failed('sandbox_hook_not_active')
        config = EvalConfig(tasks_path=data / 'tasks.jsonl', snapshots_dir=snapshots, results_dir=out / 'official',
                            submission_dir=out, models=None, sandbox='subprocess', wheels_dir=data / 'wheels',
                            timeout_seconds=timeout, verification_timeout_seconds=timeout, max_time_minutes=60,
                            max_tool_calls=100, max_turns=500)
        task = next(t for t in load_tasks(data / 'tasks.jsonl') if t.instance_id == instance)
        result['checks']['actor'] = actor_check(sandbox, extract_snapshot, snapshots / f'{instance}.tgz', task_row,
                                                found['python'], require_pytest=has_pytest)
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
            status['__failed__'] = junit_failed(xml)
            return verdict, seconds, status

        def competition():
            if not has_pytest:
                raise Failed('no_python_with_pytest')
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
                                                 p2p_not_passed=p2p_missed[:10], failed=gold_status['__failed__'][:20])
            if not gold.resolved:
                raise Failed('reference_unresolved: ' + reason_from(gold))
            if missed:
                raise Failed('reference_misses_fail_to_pass')

        try:
            competition()
            result.update(grader='competition', test_cmd=COMPETITION_CMD.format(files=' '.join(files)))
        except Failed as error:
            # The dataset's own official check, with the same actor check and leak scan already passed.
            result['competition_reason'] = str(error)
            procedure = next((json.loads(l) for l in (data / 'grader/dataset.jsonl').open()
                              if json.loads(l)['instance_id'] == instance), None) \
                if (data / 'grader/dataset.jsonl').exists() else None
            if procedure is None:
                result['dataset_reason'] = 'no_dataset_procedure'
                raise
            checked = dataset_check(procedure, task_row, tests, found['python'], snapshots / f'{instance}.tgz',
                                    max(timeout * 3, 900))
            result['checks']['dataset'] = checked
            result['dataset_reason'] = checked['reason']
            if not checked['ok']:
                raise
            result.update(grader='dataset', test_cmd=checked['test_cmd'], test_seconds=checked['seconds'])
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
        child = subprocess.Popen([sys.executable, '-c', 'import sys; m = __import__(sys.argv[1], fromlist=["_"]); '
                                  'print(getattr(m, "__file__", None))', name], stdout=subprocess.PIPE,
                                 stderr=subprocess.PIPE, universal_newlines=True)
        try:
            out, err = child.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            child.kill()
            found[path] = 'error: import timed out'
            continue
        if child.returncode:
            found[path] = 'error: exit %d: %s' % (child.returncode, (err or out).strip()[-200:])
            continue
        found[path] = out.strip().splitlines()[-1] if out.strip() else None
        break
print(json.dumps(dict(python=sys.executable, version=sys.version.split()[0], imports=found)))
'''


def actor_check(sandbox, extract_snapshot, snapshot_path, task_row, python='python3', require_pytest=True):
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
        writable = manager.exec(sandbox_id, f'test -w "$({python} -c \'import sysconfig; '
                                'print(sysconfig.get_paths()["purelib"])\')"').exit_code == 0
        code_paths = [p for p in (line[6:].strip() for line in task_row['patch'].splitlines()
                                  if line.startswith('+++ b/')) if p.endswith('.py')]
        (paths['tmp'] / 'opd_probe.py').write_text(ACTOR_PROBE)
        (paths['tmp'] / 'opd_probe.json').write_text(json.dumps(code_paths))
        # pytest is required where the competition grader grades; a dataset-graded task (its own runner) needs
        # only the interpreter.
        pytest_probe = (f'{python} -m pytest --version >/tmp/opd_pytest.err 2>&1 '
                        '|| { rc=$?; tail -c 400 /tmp/opd_pytest.err; echo "pytest --version exit $rc"; exit 3; }; '
                        if require_pytest else '')
        probe = manager.exec(sandbox_id, pytest_probe + f'{python} /tmp/opd_probe.py "$(cat /tmp/opd_probe.json)"')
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
