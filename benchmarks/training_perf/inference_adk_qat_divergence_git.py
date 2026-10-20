"""Byte-verify and commit the completed numerical diagnostics and failures."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess
import time

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / 'benchmarks/inference_records/performance/e2b_qat_20261017'
PREP = BASE / 'preparation/quality_divergence_probe_v736'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(output):
    os.chdir(ROOT)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 2**20,) * 2)
    subprocess.run(['ionice', '-c', '3', '-p', str(os.getpid())], check=True, capture_output=True)
    output.mkdir(parents=True)
    closed = json.loads((PREP / 'closed_observation_v739.json').read_text())
    assert closed['passed'] and closed['observations_complete'] and not closed['numerical_or_quality_promoted']
    manifest = json.loads((PREP / 'complete_files_v739.json').read_text())
    for name, item in manifest['files'].items():
        assert (ROOT / name).stat().st_size == item['bytes'] and sha(ROOT / name) == item['sha256']
    retain = runpy.run_path(str(BASE / 'preparation/retain_closed_setup_v490.py'))['retain']
    cpu = retain('adk-e2b-qat-logit-divergence-closure-CPU-20261020-v739', 'runs_logit_divergence_closure_CPU_v739')
    marker = PREP / 'terminal_git_intent_v741.json'
    marker.write_text(json.dumps(dict(purpose='Original108-response diagnostic and failed native control retained',
        source_manifest_sha256=sha(PREP / 'complete_files_v739.json')), indent=2) + '\n')
    files = set(manifest['files'])
    for directory in [PREP, BASE / cpu['name'], BASE / 'preparation/head_precision_actual_inputs_v740']:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str(path.relative_to(ROOT)) for path in [Path(__file__).resolve(),
        Path(__file__).with_name('inference_adk_qat_divergence_close.py')])
    files = sorted(files)
    assert all((ROOT / path).is_file() and not (ROOT / path).is_symlink() and
               (ROOT / path).stat().st_size <= 64 * 2**20 for path in files)
    assert not any('\n' in path or path.endswith('.safetensors') for path in files)
    work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v741')
    work.mkdir()
    pathspec = work / 'paths.nul'
    pathspec.write_bytes(b''.join(path.encode() + b'\0' for path in files))
    git = ['git', '-c', 'gc.auto=0', '-c', 'pack.threads=1', '-c', 'index.threads=1',
        '-c', 'core.preloadIndex=false', '-c', 'core.packedGitWindowSize=16m', '-c', 'core.packedGitLimit=64m']
    for _ in range(15):
        if not (ROOT / '.git/index.lock').exists():
            break
        time.sleep(1)
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve the active shared index lock'
    expected = subprocess.run(git + ['hash-object', '--no-filters', '--stdin-paths'],
        input='\n'.join(files) + '\n', text=True, capture_output=True, check=True, timeout=180).stdout.splitlines()
    with (work / 'commit.log').open('x') as stream:
        for command in [['add', '--force', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'],
                        ['commit', '--quiet', '--only', '-m',
                         'Preserve audited native MTP2 attention probability observations and native-repeat failure',
                         '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul']]:
            subprocess.run(git + command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=300)
    commit = subprocess.check_output(git + ['log', '-1', '--format=%H', '--', str(marker.relative_to(ROOT))], text=True).strip()
    actual = {}
    for offset in range(0, len(files), 200):
        raw = subprocess.check_output(git + ['ls-tree', '-r', '-z', '--full-tree', commit, '--', *files[offset:offset + 200]], timeout=60)
        for row in raw.split(b'\0')[:-1]:
            fields, path = row.split(b'\t', 1)
            actual[path.decode()] = fields.split()[2].decode()
    assert actual == dict(zip(files, expected, strict=True))
    result = dict(passed=True, commit=commit, verified_files=len(files), mismatches=[],
        closure_CPU_retention=cpu, original_native_repeat_failure_preserved=True,
        original_quality_regression_unchanged=True, quality_or_performance_promoted=False,
        shared_staging_preserved=True)
    for path in [PREP / 'complete_Git_verification_v741.json', output / 'completion.json']:
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
