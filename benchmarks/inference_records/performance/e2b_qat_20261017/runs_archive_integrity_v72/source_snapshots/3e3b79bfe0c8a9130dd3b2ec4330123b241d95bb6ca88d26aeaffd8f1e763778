"""Bounded, read-only integrity check before retrying failed workspace setup."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

spec=json.loads(Path(sys.argv[1]).read_text())
output=Path(sys.argv[2]);output.mkdir(parents=True,exist_ok=True)
for tool,digest in spec['tools_sha256'].items():
    with Path(tool).open('rb') as stream: assert hashlib.file_digest(stream,'sha256').hexdigest()==digest
results=[]
for item in spec['archives']:
    path=Path(item['path']);before=path.stat()
    assert [before.st_size,before.st_mtime_ns,before.st_ino]==item['identity']
    with path.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
    row=dict(path=str(path),sha256=digest,commands=[])
    results.append(row)
    for command in (['/usr/bin/gzip','--test',str(path)],['/usr/bin/tar','--list','--gzip','--file',str(path)]):
        try:
            result=subprocess.run(command,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,text=True,timeout=30)
            row['commands'].append(dict(command=command,exit_code=result.returncode,stderr=result.stderr))
        except subprocess.TimeoutExpired:
            row['commands'].append(dict(command=command,timed_out=True))
        (output/'archive_checks.json').write_text(json.dumps(results,indent=2)+'\n')
    after=path.stat()
    row['identity_unchanged']=[after.st_size,after.st_mtime_ns,after.st_ino]==item['identity']
    (output/'archive_checks.json').write_text(json.dumps(results,indent=2)+'\n')
assert all(r['identity_unchanged'] and all(c.get('exit_code')==0 for c in r['commands']) for r in results)
