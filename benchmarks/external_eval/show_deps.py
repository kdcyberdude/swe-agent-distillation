"""Print declared runtime/test dependencies of repos at a commit (helper for curating deps.json)."""
import argparse
import re
import sys
import tomllib
from pathlib import Path

from snapshots import ensure_mirror, file_at, git

parser = argparse.ArgumentParser()
parser.add_argument('--mirrors', type=Path, required=True)
parser.add_argument('--repos', nargs='+', required=True)
parser.add_argument('--rev', default='HEAD')
args = parser.parse_args()
for repo in args.repos:
    m = ensure_mirror(args.mirrors, repo)
    rev = args.rev
    print(f'===== {repo}')
    py = file_at(m, rev, 'pyproject.toml')
    if py:
        try:
            d = tomllib.loads(py)
        except Exception as e:
            d = {}
            print('  bad pyproject', e)
        proj = d.get('project', {})
        print('  deps:', proj.get('dependencies'))
        for k, v in (proj.get('optional-dependencies') or {}).items():
            print(f'  extra[{k}]:', v)
        for k, v in (d.get('dependency-groups') or {}).items():
            if re.search(r'test|dev|ci', k):
                print(f'  group[{k}]:', v)
        poetry = d.get('tool', {}).get('poetry', {})
        if poetry:
            print('  poetry deps:', poetry.get('dependencies'))
            for k, v in (poetry.get('group') or {}).items():
                print(f'  poetry group[{k}]:', v.get('dependencies'))
            print('  poetry dev:', poetry.get('dev-dependencies'))
        pt = d.get('tool', {}).get('pytest', {}).get('ini_options')
        if pt:
            print('  pytest ini:', {k: v for k, v in pt.items() if k in ('asyncio_mode', 'addopts', 'pythonpath', 'testpaths')})
    files = git('ls-tree', '-r', '--name-only', rev, cwd=m).stdout.split()
    for f in files:
        if re.search(r'(^|/)(requirements[^/]*|[^/]*requirements)\.(txt|in)$', f) and not f.startswith('docs'):
            txt = file_at(m, rev, f) or ''
            print(f'  {f}:', ' '.join(l.strip() for l in txt.splitlines() if l.strip() and not l.startswith('#'))[:400])
    for f in ('setup.py', 'setup.cfg', 'tox.ini'):
        txt = file_at(m, rev, f)
        if txt:
            for key in ('install_requires', 'tests_require', 'extras_require', 'deps =', 'asyncio_mode'):
                i = txt.find(key)
                if i >= 0:
                    print(f'  {f} {key}:', txt[i:i + 300].replace('\n', ' | '))
    sys.stdout.flush()
