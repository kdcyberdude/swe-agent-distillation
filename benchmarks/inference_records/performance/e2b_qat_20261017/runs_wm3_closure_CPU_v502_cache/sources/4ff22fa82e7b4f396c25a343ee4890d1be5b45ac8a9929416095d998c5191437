"""Losslessly share identical immutable input copies in a stopped ADK run.

Only copied snapshot archives and wheels are eligible. Workspaces, outputs,
traces, models and original datasets are never modified. The journal retains
each original file's metadata before an atomic hardlink replacement.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import uuid


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        while block := stream.read(16 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def deduplicate(directory, journal, apply=False):
    groups = defaultdict(list)
    for pattern in ('swegemma_sandbox_*/tmp/*.tgz', 'swegemma_sandbox_*/wheels/**/*.whl'):
        for path in sorted(directory.glob(pattern)):
            if path.is_symlink() or not path.is_file():
                continue
            stat = path.stat()
            groups[(path.name, stat.st_size, stat.st_mode, stat.st_uid, stat.st_gid)].append(path)
    files = saved = mismatches = 0
    with journal.open('x') as output:
        for paths in groups.values():
            if len(paths) < 2:
                continue
            canonical = {}
            for path in paths:
                stat = path.stat()
                digest = sha(path)
                if digest not in canonical:
                    canonical[digest] = path
                    mismatches += len(canonical) > 1
                    continue
                source = canonical[digest]
                if os.path.samefile(source, path):
                    continue
                row = dict(type='verified_identical_input', path=str(path), canonical=str(source), sha256=digest,
                    bytes=stat.st_size, original=dict(mode=stat.st_mode, uid=stat.st_uid, gid=stat.st_gid,
                    mtime_ns=stat.st_mtime_ns, atime_ns=stat.st_atime_ns, inode=stat.st_ino, device=stat.st_dev),
                    applied=apply)
                output.write(json.dumps(row) + '\n')
                output.flush()
                os.fsync(output.fileno())
                if apply:
                    temporary = path.with_name(path.name + '.verified-link-' + uuid.uuid4().hex)
                    os.link(source, temporary)
                    os.replace(temporary, path)
                    assert os.path.samefile(source, path) and path.stat().st_size == stat.st_size
                files += 1
                saved += stat.st_blocks * 512 if stat.st_nlink == 1 else 0
        result = dict(type='summary', duplicate_files=files, duplicate_allocated_bytes=saved,
                      different_content_kept=mismatches, applied=apply,
                      scope='All paths and bytes retained; only identical immutable input copies share an inode. '
                            'Original per-copy metadata is journaled; workspace edits and partial evidence are untouched.')
        output.write(json.dumps(result) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--journal', type=Path, required=True)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    print(json.dumps(deduplicate(args.directory, args.journal, args.apply), indent=2))
