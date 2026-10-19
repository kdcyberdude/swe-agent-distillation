"""Back up code/configuration before the explicitly authorized NVMe update.

The source is mounted read-only. Bulk data and training/resume state are excluded
at the user's request. The private destination contains file hashes and metadata;
no secret contents are printed into benchmark records.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time

SKIP_DIRS = {
    '.cache', 'cache', 'caches', '.venv', 'venv', 'env', 'envs', 'node_modules',
    'site-packages', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
    '.tox', '.ipynb_checkpoints', 'checkpoints', 'checkpoint', 'weights',
    'datasets', 'dataset', 'downloads', 'tensorboard', 'wandb', 'lost+found',
    '.Trash-1000', 'workspaces', 'workspace', 'worktrees', 'worktree', 'actors',
    'sandboxes', 'sandbox', 'checkouts', 'compile_cache', 'compiler_cache',
    'torch_compile_cache', 'triton_cache', 'cuda_cache', 'build', 'dist',
}
BULK_SUFFIXES = {'.pt', '.pth', '.ckpt', '.safetensors', '.bin', '.gguf', '.npy',
    '.npz', '.arrow', '.parquet', '.h5', '.hdf5', '.pkl', '.pickle', '.zip',
    '.gz', '.xz', '.zst', '.tar', '.iso', '.wav', '.mp3', '.mp4', '.mkv', '.flac',
    '.onnx', '.tflite', '.so', '.a', '.o', '.pyc', '.pyo', '.sqlite', '.sqlite3', '.db'}
SOURCE_SUFFIXES = {'.py', '.sh', '.bash', '.zsh', '.bat', '.ps1', '.c', '.cc', '.cpp',
    '.cu', '.h', '.hpp', '.rs', '.go', '.js', '.jsx', '.ts', '.tsx', '.vue', '.html',
    '.css', '.scss', '.json', '.json5', '.yaml', '.yml', '.toml', '.ini', '.cfg',
    '.conf', '.md', '.rst', '.txt', '.ipynb', '.patch', '.diff', '.service', '.timer',
    '.cmake', '.xml', '.proto', '.csv', '.jsonl', '.log', '.lock'}
EXPERIMENT_ROOTS = {'gemma_swe_artifacts', 'gemma-swe-training-perf', 'ptcgrl-runs',
                    'ptcgrl-logs', 'ptcgrl-tensorboard', 'ptcgrl-tensorboard-views'}


def skip_directory(relative):
    name = relative.name.lower()
    if relative.parts[0] in EXPERIMENT_ROOTS and (name == '.git' or len(relative.parts) > 7
            or re.search(r'(^|[-_])(cache|venv|env)([-_]|$)', name) or name == 'toolchains'):
        return True
    if name in {'models', 'model', 'data'}:
        return True
    if '.git' in relative.parts:
        return name == 'lfs'
    if name in SKIP_DIRS or re.match(r'^(checkpoint|ckpt|optimizer|rng_state|resume_state)[-_0-9]', name):
        return True
    if relative.parts[0] in EXPERIMENT_ROOTS and name in {'data', 'models', 'model', 'repos', 'repo', 'tmp', 'temp'}:
        return True
    return relative.parts[0] in {'hub', 'ds_cache', 'models', 'data', 'tmp', 'deferred'}


def keep_file(relative, size, tracked=False):
    name = relative.name.lower()
    if '.git' in relative.parts:
        return 'lfs' not in relative.parts
    if relative.suffix.lower() in {'.json', '.jsonl', '.yaml', '.yml'} and re.match(r'^(optimizer|scheduler_state|trainer_state|training_state|rng_state|resume_state|scaler_state)([._-]|$)', name):
        return False
    if relative.suffix.lower() in BULK_SUFFIXES:
        return False
    limit = 256 * 2**20 if relative.suffix.lower() in {'.py', '.ipynb', '.cpp', '.h', '.cu'} else 16 * 2**20
    return size <= limit and (tracked or relative.suffix.lower() in SOURCE_SUFFIXES
            or name.startswith('.env') or name in {'makefile', 'dockerfile', 'license', 'copying',
                'readme', 'cmakelists.txt', '.gitignore', '.gitattributes', '.gitmodules'}
            or (relative.suffix == '' and size <= 2**20))


def inventory(source):
    selected, skipped, errors, repos = set(), Counter(), [], []
    directories_seen, last_progress = 0, time.monotonic()
    for base, directories, files in os.walk(source, followlinks=False, onerror=lambda e: errors.append(str(e))):
        folder = Path(base)
        directories_seen += 1
        if time.monotonic() - last_progress > 5:
            print(json.dumps(dict(event='inventory_progress', directories=directories_seen, selected=len(selected))), flush=True)
            last_progress = time.monotonic()
        if folder.relative_to(source).parts and folder.relative_to(source).parts[0] not in EXPERIMENT_ROOTS and (folder / '.git').exists() and '.git' not in folder.relative_to(source).parts:
            repos.append(folder.relative_to(source).as_posix())
            proc = subprocess.run(['git', '-c', 'safe.directory=' + str(folder), '-C', str(folder),
                'ls-files', '-z', '--cached', '--others', '--exclude-standard'], capture_output=True)
            if proc.returncode:
                errors.append('git inventory failed: ' + str(folder.relative_to(source)))
            else:
                for raw in proc.stdout.split(b'\0'):
                    if not raw:
                        continue
                    path = folder / os.fsdecode(raw)
                    try:
                        info = path.lstat()
                    except FileNotFoundError:
                        continue  # A tracked deletion is preserved by the absent working-tree file.
                    relative = path.relative_to(source)
                    if stat.S_ISREG(info.st_mode) and not path.resolve().is_relative_to(source):
                        continue
                    if stat.S_ISLNK(info.st_mode) or stat.S_ISREG(info.st_mode) and keep_file(relative, info.st_size, True):
                        selected.add(relative.as_posix())
        for name in list(directories):
            path = folder / name
            relative = path.relative_to(source)
            if path.is_symlink():
                selected.add(relative.as_posix()); directories.remove(name)
            elif skip_directory(relative):
                skipped['pruned_directories'] += 1; directories.remove(name)
        for name in files:
            path = folder / name
            relative = path.relative_to(source)
            try:
                info = path.lstat()
            except OSError as exc:
                errors.append(str(exc)); continue
            if stat.S_ISLNK(info.st_mode) or stat.S_ISREG(info.st_mode) and keep_file(relative, info.st_size):
                selected.add(relative.as_posix())
            else:
                skipped['excluded_files'] += 1
    sizes = Counter()
    for relative in selected:
        path = source / relative
        if not path.is_symlink():
            sizes[Path(relative).parts[0]] += path.stat().st_size
    return dict(files=sorted(selected), repositories=sorted(set(repos)), bytes_by_root=dict(sizes),
                bytes=sum(sizes.values()), skipped=dict(skipped), errors=errors)


def digest(path, fresh=False):
    with path.open('rb') as stream:
        if fresh:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def copy_verified(source, destination, plan):
    assert not plan['errors'], plan['errors']
    target = destination / 'alex'
    target.mkdir(mode=0o700, exist_ok=False)
    total = 0
    with (destination / 'manifest.jsonl').open('x') as manifest:
        for index, relative in enumerate(plan['files'], 1):
            src, dst = source / relative, target / relative
            info = src.lstat()
            dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            row = dict(path=relative, mode=stat.S_IMODE(info.st_mode), uid=info.st_uid,
                       gid=info.st_gid, mtime_ns=info.st_mtime_ns)
            if src.is_symlink():
                row.update(type='symlink', target=os.readlink(src))
                dst.symlink_to(row['target'])
                assert os.readlink(dst) == row['target']
            else:
                shutil.copy2(src, dst, follow_symlinks=False)
                source_hash, backup_hash = digest(src), digest(dst)
                assert source_hash == backup_hash, relative
                after = src.stat()
                assert (info.st_size, info.st_mtime_ns) == (after.st_size, after.st_mtime_ns), relative
                row.update(type='file', bytes=info.st_size, sha256=source_hash)
                total += info.st_size
            manifest.write(json.dumps(row) + '\n')
            if index % 1000 == 0:
                manifest.flush()
                print(json.dumps(dict(event='copy_progress', files=index, bytes=total)), flush=True)
        manifest.flush(); os.fsync(manifest.fileno())
    os.sync()
    summary = dict(verified=True, files=len(plan['files']), bytes=total, completed_unix=time.time(),
                   manifest_sha256=digest(destination / 'manifest.jsonl'),
                   scope='Code, configs, Git metadata except LFS content, small records. No datasets, model weights, checkpoints, optimizer/training/resume state, environments or caches. Not a full-disk backup.')
    (destination / 'verified_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary), flush=True)


def verify_source(source, destination):
    files = total = 0
    for line in (destination / 'manifest.jsonl').read_text().splitlines():
        row = json.loads(line)
        relative = Path(row['path'])
        assert not relative.is_absolute() and '..' not in relative.parts
        path = source / relative
        if row['type'] == 'symlink':
            assert path.is_symlink() and os.readlink(path) == row['target'], row['path']
        else:
            assert path.is_file() and not path.is_symlink(), row['path']
            assert digest(path, fresh=True) == row['sha256'], row['path']
            total += row['bytes']
        files += 1
        if files % 1000 == 0:
            print(json.dumps(dict(event='post_update_verify_progress', files=files, bytes=total)), flush=True)
    result = dict(verified=True, files=files, bytes=total, completed_unix=time.time(),
                  method='Compare every selected file and symlink with the pre-update SHA-256 manifest; advise dropping clean file pages before each hash.')
    (destination / 'post_update_verified.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['inventory', 'copy', 'verify'])
    args = parser.parse_args()
    source, destination = Path('/source'), Path('/backup')
    if args.action == 'inventory':
        plan = inventory(source)
        (destination / 'inventory.json').write_text(json.dumps(plan, indent=2) + '\n')
        print(json.dumps({k: v for k, v in plan.items() if k not in ('files', 'repositories')}, indent=2), flush=True)
        print(json.dumps({'repositories': len(plan['repositories']), 'selected_files': len(plan['files'])}), flush=True)
        if plan['errors']:
            raise RuntimeError('Inventory has unreadable entries')
    elif args.action == 'copy':
        copy_verified(source, destination, json.loads((destination / 'inventory.json').read_text()))
    else:
        verify_source(source, destination)
