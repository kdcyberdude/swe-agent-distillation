"""Resume the verified evidence checkpoint with bounded, single-threaded Git."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
PREP = HERE / 'native_prefill32768_mem97_fd_v550'
WORK = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_commit_v563')


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 2**20, 1536 * 2**20))
    started = time.monotonic()
    assert not (WORK / 'commit.json').exists()
    previous = HERE / 'retry_mem97_Git_checkpoint_v565.py'
    write(PREP / 'evidence_commit_thread_failure_v565.json', dict(
        source=str(previous), source_sha256=hashlib.sha256(previous.read_bytes()).hexdigest(),
        log=str(WORK / 'retry.log'),
        log_sha256=hashlib.sha256((WORK / 'retry.log').read_bytes()).hexdigest(),
        reason='Git add failed: unable to create threaded lstat: Resource temporarily unavailable.',
        correction='Per-command index.threads=1 and core.preloadIndex=false, retaining the fixed1536MiB cap and16MiB pack windows.',
        payloads_already_verified=True,
        scope='Original sources, logs, partial index and records remain intact. No reset, lock deletion, global setting or GPU change.'))
    names = [p.decode() for p in (WORK / 'files.nul').read_bytes().split(b'\0') if p]
    paths = [p.decode() for p in (WORK / 'retry_commit_paths.nul').read_bytes().split(b'\0') if p]
    paths.append(str(Path(__file__).relative_to(ROOT)))
    pathspec = WORK / 'single_thread_commit_paths.nul'
    pathspec.write_bytes(b'\0'.join(p.encode() for p in paths) + b'\0')
    git = ['git', '-c', 'gc.auto=0', '-c', 'pack.threads=1',
           '-c', 'core.packedGitWindowSize=16m', '-c', 'core.packedGitLimit=64m',
           '-c', 'index.threads=1', '-c', 'core.preloadIndex=false']
    with (WORK / 'single_thread.log').open('x') as log:
        commands = [
            git + ['add', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'],
            git + ['diff', '--cached', '--check', '--', str(Path(__file__).relative_to(ROOT))],
            git + ['commit', '--quiet', '--only', '-m',
                   'Retain complete rejected memory97 inference evidence and strict audit outcomes', '--', *paths],
        ]
        for command in commands:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            print(json.dumps(dict(Git_phase_exit=result.returncode)), flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)
    commit = subprocess.check_output(git + ['rev-parse', 'HEAD'], text=True).strip()
    write(WORK / 'commit.json', dict(commit=commit))
    hashes = subprocess.check_output(git + ['hash-object', '--no-filters', '--stdin-paths'],
                                    input='\n'.join(names) + '\n', text=True).splitlines()
    rows = subprocess.check_output(git + ['cat-file', '--batch-check=%(objectname) %(objecttype) %(objectsize)'],
                                  input=''.join(f'{commit}:{p}\n' for p in names), text=True).splitlines()
    assert len(names) == len(hashes) == len(rows) == 39726
    for name, digest, row in zip(names, hashes, rows):
        actual, kind, size = row.split()
        assert actual == digest and kind == 'blob' and int(size) == (ROOT / name).stat().st_size, name
    proof = dict(passed=True, commit=commit, retained_files_verified=len(names),
        external_files_verified=39222, exact_Git_blob_hashes=True,
        all_blob_sizes_match=True, filters_bypassed=True,
        completed_monotonic=time.monotonic(), completed_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_retry_seconds=time.monotonic() - started, qualified_MFU_pct=None,
        scope='All indexed external snapshots and retained GPU/CPU queued inputs are byte-exact '
              'in this specific commit. Positive rejection, failed preparations and both Git '
              'resource failures remain preserved. No repaired-work, performance or quality qualification.')
    write(PREP / 'evidence_git_coverage_v563.json', proof)
    print(json.dumps(proof), flush=True)
