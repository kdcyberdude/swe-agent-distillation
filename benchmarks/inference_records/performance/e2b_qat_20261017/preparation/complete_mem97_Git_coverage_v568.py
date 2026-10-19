"""Include the ignored frozen source archive and finish exact evidence coverage."""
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
GIT = ['git', '-c', 'gc.auto=0', '-c', 'pack.threads=1', '-c', 'index.threads=1',
       '-c', 'core.preloadIndex=false', '-c', 'core.packedGitWindowSize=16m',
       '-c', 'core.packedGitLimit=64m']


def write(path, value):
    with path.open('x') as stream:
        stream.write(json.dumps(value, indent=2) + '\n')


if __name__ == '__main__':
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 2**20, 1536 * 2**20))
    started = time.monotonic()
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve the other live Git transaction.'
    initial = json.loads((WORK / 'commit.json').read_text())['commit']
    record = Path('benchmarks/inference_records/performance/e2b_qat_20261017/runs_native_prefill32768_mem97_fd_v550/20261019T214635Z-46f3da3b')
    archive = record / 'prepared_sources/submission.zip'
    failure = PREP / 'evidence_commit_archive_exception_v568.json'
    write(failure, dict(initial_commit=initial, initial_retained_files=39726,
        independently_checked_Git_rows=39726, missing_blobs=1, missing_path=str(archive),
        original_verifier='retry_mem97_Git_checkpoint_v566.py:64: ValueError: not enough values to unpack (expected3, got2)',
        reason='Root submission.zip ignore rule excluded this exact retained frozen source archive.',
        correction='Run-local !prepared_sources/submission.zip exception; original bytes and partial commit preserved.',
        original_record_zip_sha256=hashlib.sha256((ROOT / archive).read_bytes()).hexdigest(),
        qualified_MFU_pct=None))
    paths = [str(record / '.gitignore'), str(archive),
             str(failure.relative_to(ROOT)), str(Path(__file__).relative_to(ROOT)),
             str((PREP / 'RESULTS.md').relative_to(ROOT)),
             str((HERE / 'native_KV_pool_v555').relative_to(ROOT))]
    pathspec = WORK / 'archive_completion_paths.nul'
    pathspec.write_bytes(b'\0'.join(p.encode() for p in paths) + b'\0')
    with (WORK / 'archive_completion.log').open('x') as log:
        for command in [GIT + ['add', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'],
                        GIT + ['diff', '--cached', '--check', '--', *paths],
                        GIT + ['commit', '--quiet', '--only', '-m',
                               'Complete rejected inference archive inclusion and resolve memory97 pools', '--', *paths]]:
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
            print(json.dumps(dict(Git_phase_exit=result.returncode)), flush=True)
            if result.returncode:
                raise SystemExit(result.returncode)
    commit = subprocess.check_output(GIT + ['rev-parse', 'HEAD'], text=True).strip()
    write(WORK / 'completion_commit_v568.json', dict(commit=commit))
    names = [p.decode() for p in (WORK / 'files.nul').read_bytes().split(b'\0') if p]
    expected_path, actual_path = WORK / 'expected_blobs_v568.txt', WORK / 'actual_blobs_v568.txt'
    with expected_path.open('x') as out:
        subprocess.run(GIT + ['hash-object', '--no-filters', '--stdin-paths'],
                       input='\n'.join(names) + '\n', text=True, stdout=out, check=True)
    print(json.dumps(dict(payload_Git_hashes_recorded=True)), flush=True)
    with actual_path.open('x') as out:
        subprocess.run(GIT + ['cat-file', '--batch-check=%(objectname) %(objecttype) %(objectsize)'],
                       input=''.join(f'{commit}:{p}\n' for p in names), text=True, stdout=out, check=True)
    hashes, rows = expected_path.read_text().splitlines(), actual_path.read_text().splitlines()
    assert len(names) == len(hashes) == len(rows) == 39726
    for name, digest, row in zip(names, hashes, rows):
        fields = row.split()
        assert len(fields) == 3, (name, fields)
        actual, kind, size = fields
        assert actual == digest and kind == 'blob' and int(size) == (ROOT / name).stat().st_size, name
    proof = dict(passed=True, commit=commit, initial_partial_commit=initial,
        retained_files_verified=len(names), external_files_verified=39222,
        exact_Git_blob_hashes=True, all_blob_sizes_match=True, filters_bypassed=True,
        completed_monotonic=time.monotonic(), completed_utc=datetime.now(timezone.utc).isoformat(),
        elapsed_retry_seconds=time.monotonic() - started, qualified_MFU_pct=None,
        verification_outputs=dict(expected=str(expected_path), actual=str(actual_path)),
        scope='Every indexed external snapshot and retained GPU/CPU input, including the exact '
              'frozen source archive, is byte-exact in this specific commit. Positive rejection, '
              'failed preparations and checkpoint failures remain preserved. No performance, '
              'repaired-work or quality qualification.')
    write(PREP / 'evidence_git_coverage_v563.json', proof)
    print(json.dumps(proof), flush=True)
