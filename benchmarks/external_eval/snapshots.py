"""Step 3a: build official-layout snapshots (<instance_id>.tgz, rooted at ./) at each base commit.

A snapshot contains the working tree plus a .git holding only the base commit's ancestry on branch
`main` (no remotes, tags, PR refs, reflogs or future objects), with the official Agent identity.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


def git(*args, cwd=None, check=True):
    return subprocess.run(['git', *args], cwd=cwd, check=check, capture_output=True, text=True,
                          env={**os.environ, 'GIT_TERMINAL_PROMPT': '0'})


def ensure_mirror(mirrors: Path, repo: str) -> Path:
    path = mirrors / (repo.replace('/', '__') + '.git')
    if not path.exists():
        mirrors.mkdir(parents=True, exist_ok=True)
        git('clone', '--bare', '--quiet', f'https://github.com/{repo}.git', str(path))
    return path


def has_commit(mirror: Path, sha: str) -> bool:
    return git('cat-file', '-e', f'{sha}^{{commit}}', cwd=mirror, check=False).returncode == 0


def fetch_missing(mirror: Path, repo: str, sha: str) -> None:
    """Base commits outside default-branch history: GitHub serves any reachable sha by id."""
    git('fetch', '--quiet', f'https://github.com/{repo}.git', sha, cwd=mirror)


def build_snapshot(mirror: Path, sha: str, dest: Path) -> dict:
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        ws = Path(tmp) / 'ws'
        ws.mkdir()
        git('init', '--quiet', '-b', 'main', cwd=ws)
        git('-c', 'protocol.version=2', 'fetch', '--quiet', '--no-tags', str(mirror), sha, cwd=ws)
        git('reset', '--quiet', '--hard', sha, cwd=ws)
        git('config', 'user.email', 'agent@eval', cwd=ws)
        git('config', 'user.name', 'Agent', cwd=ws)
        (ws / '.git' / 'FETCH_HEAD').unlink(missing_ok=True)
        git('reflog', 'expire', '--expire=now', '--all', cwd=ws)
        git('gc', '--quiet', '--prune=now', cwd=ws)
        head = git('rev-parse', 'HEAD', cwd=ws).stdout.strip()
        assert head == sha, (head, sha)
        assert git('status', '--porcelain', cwd=ws).stdout == ''
        commits = int(git('rev-list', '--count', 'HEAD', cwd=ws).stdout)
        refs = git('for-each-ref', '--format=%(refname)', cwd=ws).stdout.split()
        assert refs == ['refs/heads/main'], refs
        part = dest.with_suffix('.tgz.part')
        with tarfile.open(part, 'w:gz', compresslevel=6) as tar:
            tar.add(ws, arcname='.')
        part.rename(dest)
    return dict(head=head, commits=commits, bytes=dest.stat().st_size)


def tree_layout(mirror: Path, sha: str) -> dict:
    """Facts used by the selector: src layout, compiled-extension markers, top-level files."""
    names = git('ls-tree', '--name-only', sha, cwd=mirror).stdout.split()
    all_files = git('ls-tree', '-r', '--name-only', sha, cwd=mirror).stdout.split()
    native = [f for f in all_files if f.endswith(('.pyx', '.c', '.cpp', '.rs')) and not f.startswith(('tests/', 'docs/'))]
    return dict(src_layout='src' in names, top=names, native_sources=len(native),
                cargo='Cargo.toml' in names)


def file_at(mirror: Path, sha: str, path: str) -> str | None:
    res = git('show', f'{sha}:{path}', cwd=mirror, check=False)
    return res.stdout if res.returncode == 0 else None
