import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def retain(source, destination):
    destination.mkdir(parents=True, exist_ok=True)
    rows=[]
    for directory, children, files in os.walk(source):
        children[:]=sorted(n for n in children if n not in {'tmp','cache','ipc','__pycache__','barriers','.git','workspace','workspaces'} and not (n=='mirage' and source.name.startswith('mirage_fp8_codegen')))
        for name in sorted(files):
            path=Path(directory)/name;relative=path.relative_to(source)
            if name=='retention_manifest.json' or path.is_symlink() or not path.is_file():continue
            if path.suffix in {'.o','.so','.a','.cubin','.pyc'} and source.name.startswith('mirage_fp8_codegen'):continue
            if any(s in name.lower() for s in ('reference.patch','verifier.patch','token.json','credentials')):continue
            try:
                with path.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
            except PermissionError:
                rows.append(dict(relative=str(relative),status='unreadable retained at source'));continue
            copy=(path.suffix in {'.json','.jsonl','.log','.txt','.py','.cu','.cc','.cuh','.patch','.md','.yaml','.ptx','.csv','.sh','.toml'} or 'sources' in relative.parts or name in {'Dockerfile','.dockerignore','LICENSE'}) and path.stat().st_size<100_000_000
            target=destination/relative
            if copy:
                target.parent.mkdir(parents=True,exist_ok=True)
                if target.exists():
                    assert hashlib.sha256(target.read_bytes()).hexdigest()==digest, str(target)
                else:shutil.copyfile(path,target)
            rows.append(dict(relative=str(relative),bytes=path.stat().st_size,sha256=digest,copied=copy,external=None if copy else str(path)))
    manifest=destination/'retention_manifest.json'
    manifest.write_text(json.dumps(dict(source=str(source),scope='Immutable lightweight evidence copied; large profiles/tensors/binaries retained externally with hashes. Runtime workspaces/caches excluded. No verifier/reference patch copied.',files=rows),indent=2)+'\n')
    print(json.dumps(dict(source=str(source),destination=str(destination),files=len(rows))))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('source',type=Path);parser.add_argument('destination',type=Path)
    args=parser.parse_args();retain(args.source,args.destination)
