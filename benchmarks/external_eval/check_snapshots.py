"""Audit staged snapshots: HEAD == base_commit, only refs/heads/main, no file a hidden test patch adds,
and the reference fix's post-image blobs absent from the object store."""
import argparse
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('--root', type=Path, required=True)
parser.add_argument('--ids', type=Path, required=True)
parser.add_argument('--out', type=Path)
args = parser.parse_args()
tasks = {json.loads(l)['instance_id']: json.loads(l) for l in (args.root / 'tasks.jsonl').open()}
problems = {}
for iid in json.loads(args.ids.read_text()):
    t = tasks[iid]
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(args.root / 'snapshots' / f'{iid}.tgz') as tar:
            tar.extractall(tmp, filter='data')
        g = lambda *a: subprocess.run(['git', '-C', tmp, *a], capture_output=True, text=True).stdout.strip()
        issues = []
        if g('rev-parse', 'HEAD') != t['base_commit']:
            issues.append('head_mismatch')
        if g('for-each-ref', '--format=%(refname)') != 'refs/heads/main':
            issues.append('extra_refs')
        for path in re.findall(r'^\+\+\+ b/(.+)$', t['test_patch'], re.M):
            if re.search(rf'^--- /dev/null\n\+\+\+ b/{re.escape(path)}$', t['test_patch'], re.M) and (Path(tmp) / path).exists():
                issues.append(f'hidden_test_file_present:{path}')
        # post-fix blob ids from the reference diff "index a..b" lines must not exist in the snapshot
        for new in re.findall(r'^index [0-9a-f]+\.\.([0-9a-f]+)', t['patch'], re.M):
            if set(new) != {'0'} and not 'e69de29bb2d1d6434b8b29ae775ad8c2e48c5391'.startswith(new) and g('cat-file', '-t', new) == 'blob':
                issues.append(f'fix_blob_present:{new}')
        if issues:
            problems[iid] = issues
report = dict(checked=len(json.loads(args.ids.read_text())), problems=problems)
if args.out:
    args.out.write_text(json.dumps(report, indent=1) + '\n')
print(json.dumps(report, indent=1))
