"""User-authorized obsolete Gemma/SWE artifact cleanup, with explicit path guards."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
ARTIFACTS = Path('/alex/gemma_swe_artifacts')
E2B = ARTIFACTS / 'adk_e2b_qat_32k_20261017'
QUEUE = ARTIFACTS / 'benchmarks/results/training_perf/gpu_queue'


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def identity(path):
    s = path.lstat()
    return dict(device=s.st_dev, inode=s.st_ino, mode=s.st_mode)


def plan():
    backup = json.loads((HERE / 'code_backup_manifest.json').read_text())
    protected = [ARTIFACTS / 'models',
        E2B / 'prepared_full_attention_capture_v77/work/capture',
        E2B / 'prepared_mtp_native_compat_v242/reference',
        E2B / 'compiler_seed_recovered_v17',
        E2B / 'prepared_mtp4_M32_seeded_setup16_CPU26_v395/prepared',
        E2B / 'prepared_root_scratch_v423/prepared',
        E2B / 'prepared_root_scratch_v423/compaction_state']
    protected += [Path(r['resolved_path']) for r in backup['preserved_runtime_pin_records']]
    # Admission state and held plans remain; only terminal job payloads retire.
    protected += [p for p in QUEUE.iterdir() if p.name not in (
        'jobs', 'superseded_ready', 'withdrawn', 'rejected', 'rescheduled', 'cancelled', 'superseded')]
    live = json.loads(Path('/tmp/gemma-swe-live-references.json').read_text())
    protected += [Path(p) for process in live['references'] for p in process['paths']]
    protected = sorted(set(p for p in protected if p.exists()), key=str)
    roots = [p for p in Path('/alex').iterdir() if p.name.startswith('gemma')
             or p.name == 'gspo_mfu10_live_20261013']
    aliases = [str(p) for p in roots if p.is_symlink()]
    roots = [p for p in roots if p.is_dir() and not p.is_symlink()]
    candidates = []

    def visit(path):
        if path in protected:
            return
        if any(p.is_relative_to(path) for p in protected):
            assert path.is_dir() and not path.is_symlink(), path
            for child in sorted(path.iterdir()):
                visit(child)
        else:
            candidates.append(dict(path=str(path), **identity(path)))

    for root in roots:
        for child in sorted(root.iterdir()):
            visit(child)
    for row in candidates:
        p = Path(row['path'])
        assert any(p != root and p.is_relative_to(root) for root in roots)
        assert not any(p == keep or keep.is_relative_to(p) for keep in protected)
    disk = shutil.disk_usage(ARTIFACTS)
    result = dict(user_authorized=True, authorization='2026-10-19 user requests obsolete Gemma/SWE '
        'logs/artifacts/runs/checkpoints/states cleanup across sessions; user explicitly keeps current model/dataset inputs.',
        code_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        roots=list(map(str,roots)), aliases=aliases, candidates=candidates,
        protected=[dict(path=str(p), mutable=p.parent == QUEUE, **identity(p)) for p in protected],
        before_disk=dict(total=disk.total,used=disk.used,free=disk.free),
        scope='Explicit children only; unrelated Alex folders, model/data inputs, live references, '
              'queue state and current input bundles remain. Historical raw experiments retire '
              'under this later user authorization; Git source and existing evidence remain.')
    write(HERE / 'deletion_manifest.json', result)
    print(json.dumps(dict(candidates=len(candidates),protected=len(protected),roots=result['roots'],
        aliases=aliases,before_free_GiB=disk.free/2**30)),flush=True)


def execute(manifest_path, result_dir):
    manifest = json.loads(manifest_path.read_text())
    assert manifest['user_authorized']
    roots = list(map(Path,manifest['roots']))
    protected = [Path(r['path']) for r in manifest['protected']]
    assert (QUEUE / 'PAUSED').is_file(), 'Admission must remain paused during deletion'
    # Recheck every protected inode before the first destructive operation.
    for row in manifest['protected']:
        if not row['mutable']:
            assert identity(Path(row['path'])) == {k:row[k] for k in ('device','inode','mode')}, row['path']
    started = time.monotonic()
    completed = 0
    errors = []
    with (result_dir / 'deletion_events.jsonl').open('a',buffering=1) as log:
        for row in manifest['candidates']:
            path = Path(row['path'])
            assert any(path != root and path.is_relative_to(root) for root in roots), path
            assert not any(path == keep or keep.is_relative_to(path) for keep in protected), path
            assert identity(path) == {k:row[k] for k in ('device','inode','mode')}, path
            try:
                if stat.S_ISDIR(row['mode']):
                    shutil.rmtree(path)
                else:
                    path.unlink()
                assert not path.exists() and not path.is_symlink()
                completed += 1
                log.write(json.dumps(dict(path=str(path),deleted=True))+'\n')
            except OSError as exc:
                errors.append(dict(path=str(path),error=str(exc)))
                log.write(json.dumps(dict(path=str(path),deleted=False,error=str(exc)))+'\n')
            if completed % 50 == 0:
                print(json.dumps(dict(completed=completed,total=len(manifest['candidates']),
                    elapsed_seconds=round(time.monotonic()-started,1),
                    free_GiB=round(shutil.disk_usage(ARTIFACTS).free/2**30,2))),flush=True)
    for row in manifest['protected']:
        if not row['mutable']:
            assert identity(Path(row['path'])) == {k:row[k] for k in ('device','inode','mode')}, row['path']
    disk = shutil.disk_usage(ARTIFACTS)
    result = dict(finished_utc=datetime.now(timezone.utc).isoformat(),completed=completed,
        planned=len(manifest['candidates']),errors=errors,protected_inodes_preserved=True,
        elapsed_seconds=time.monotonic()-started,after_disk=dict(total=disk.total,used=disk.used,free=disk.free),
        reclaimed_bytes=disk.free-manifest['before_disk']['free'],
        manifest_sha256=hashlib.sha256(manifest_path.read_bytes()).hexdigest())
    write(result_dir / 'execution.json',result)
    print(json.dumps(result),flush=True)
    assert not errors, 'Retain errors and finish remaining authorized paths explicitly'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',type=Path)
    parser.add_argument('--result-dir',type=Path)
    args=parser.parse_args()
    if args.execute:
        execute(args.execute,args.result_dir)
    else:
        plan()
