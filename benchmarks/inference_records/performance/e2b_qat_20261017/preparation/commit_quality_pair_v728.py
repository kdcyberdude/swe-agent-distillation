"""Commit and byte-verify the closed quality pair, preserving shared staging."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import runpy
import subprocess

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
PREP = HERE / 'quality_pair_closure_v716'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(output):
    os.chdir(ROOT)
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    resource.setrlimit(resource.RLIMIT_AS, (1536 * 2**20,) * 2)
    subprocess.run(['ionice', '-c', '3', '-p', str(os.getpid())], check=True, capture_output=True)
    output.mkdir(parents=True)
    work = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/evidence_git_v728')
    work.mkdir()
    closed = json.loads((PREP / 'closed_pair_v716.json').read_text())
    assert closed['passed'] and closed['evidence_complete'] and not closed['candidate_quality_passed']
    manifest = json.loads((PREP / 'complete_files_v716.json').read_text())
    for path, item in manifest['files'].items():
        assert (ROOT / path).stat().st_size == item['bytes'] and sha(ROOT / path) == item['sha256']
    for path, item in manifest['large_file_reconstructions'].items():
        digest = hashlib.sha256()
        for stored in item['stored_paths']:
            with (ROOT / stored).open('rb') as stream:
                while chunk := stream.read(2**20):
                    digest.update(chunk)
        assert digest.hexdigest() == item['sha256'] == sha(ROOT / path)
    retain = runpy.run_path(str(HERE / 'retain_closed_setup_v490.py'))['retain']
    rpc = retain('adk-e2b-qat-native-RPC-integration-CPU-20261020-v719', 'runs_native_RPC_integration_CPU_v719')
    corrected_rpc = retain('adk-e2b-qat-native-RPC-integration-CPU-20261020-v724', 'runs_native_RPC_integration_CPU_v724')
    retention_cpu = retain('adk-e2b-qat-frozen-quality-pair-retention-CPU-20261020-v726', 'runs_quality_pair_retention_CPU_v726')
    rpc_report = json.loads((BASE / corrected_rpc['name'] / 'worker/completion.json').read_text())
    assert rpc_report['passed'] and rpc_report['tests'] == 5 and rpc_report['errors'] == rpc_report['failures'] == 0
    with (HERE / 'native_RPC_integration_v718/closed_CPU_v728.json').open('x') as stream:
        json.dump(dict(passed=True, original_failed_retention=rpc, corrected_retention=corrected_rpc, CPU_report=rpc_report, serving_admitted=False, performance_qualified=False, quality_qualified=False), stream, indent=2)
        stream.write('\n')
    marker = PREP / 'terminal_git_intent_v728.json'
    with marker.open('x') as stream:
        json.dump(dict(purpose='Frozen quality pair with original GSM regression retained',
                       file_manifest_sha256=sha(PREP / 'complete_files_v716.json')), stream, indent=2)
        stream.write('\n')
    files = set(manifest['files'])
    for directory in [PREP, HERE / 'quality_MTP2_native_control_v692', HERE / 'quality_native_AA_v710',
                      HERE / 'native_RPC_integration_v718', BASE / rpc['name'], BASE / corrected_rpc['name'], BASE / retention_cpu['name']]:
        files.update(str(path.relative_to(ROOT)) for path in directory.rglob('*') if path.is_file())
    files.update(str((HERE / name).relative_to(ROOT)) for name in [
        'close_quality_pair_v716.py', 'close_quality_pair_v726.py', 'commit_quality_pair_v722.py', 'commit_quality_pair_v725.py', 'commit_quality_pair_v727.py', Path(__file__).name,
        'native_MTP2_extra5090_144_128_fd_v668/source_checkpoint_v713.json'])
    files.update(str((ROOT / 'benchmarks/training_perf' / name).relative_to(ROOT)) for name in [
        'inference_adk_qat_native_rpc.py', 'test_inference_adk_qat_native_rpc.py',
        'test_inference_adk_qat_native_rpc_v2.py', 'inference_adk_qat_quality_pair_retention.py',
        'inference_adk_qat_quality_pair_git.py', 'inference_adk_qat_quality_pair_retention_v2.py',
        'inference_adk_qat_quality_pair_git_v2.py', 'inference_adk_qat_quality_pair_git_v3.py'])
    files = sorted(files)
    assert all((ROOT / path).is_file() and not (ROOT / path).is_symlink()
               and (ROOT / path).stat().st_size <= 64 * 2**20 for path in files)
    assert not any(path.endswith('.safetensors') or '\n' in path for path in files)
    pathspec = work / 'file_paths.nul'
    pathspec.write_bytes(b''.join(path.encode() + b'\0' for path in files))
    git = ['git', '-c', 'gc.auto=0', '-c', 'pack.threads=1', '-c', 'index.threads=1',
           '-c', 'core.preloadIndex=false', '-c', 'core.packedGitWindowSize=16m', '-c', 'core.packedGitLimit=64m']
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve the active shared index lock'
    expected = subprocess.run(git + ['hash-object', '--no-filters', '--stdin-paths'],
        input='\n'.join(files) + '\n', text=True, capture_output=True, check=True, timeout=180).stdout.splitlines()
    with (work / 'commit.log').open('x') as stream:
        for command in [['add', '--force', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'],
                        ['commit', '--quiet', '--only', '-m',
                         'Preserve failed MTP2 quality qualification and native repeat with complete raw evidence',
                         '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul']]:
            subprocess.run(git + command, stdout=stream, stderr=subprocess.STDOUT, check=True, timeout=300)
    commit = subprocess.check_output(git + ['log', '-1', '--format=%H', '--', str(marker.relative_to(ROOT))], text=True).strip()
    actual = {}
    for offset in range(0, len(files), 200):
        tree = subprocess.check_output(git + ['ls-tree', '-r', '-z', '--full-tree', commit, '--', *files[offset:offset + 200]], timeout=60)
        for row in tree.split(b'\0')[:-1]:
            fields, path = row.split(b'\t', 1)
            actual[path.decode()] = fields.split()[2].decode()
    assert set(actual) == set(files)
    mismatches = [path for path, digest in zip(files, expected, strict=True) if actual[path] != digest]
    result = dict(passed=not mismatches, commit=commit, verified_files=len(files), mismatches=mismatches,
        verified_raw_reconstructions=len(manifest['large_file_reconstructions']), native_RPC_retention=rpc, native_RPC_corrected_retention=corrected_rpc, corrected_quality_retention_CPU=retention_cpu,
        original_quality_regression_preserved=True, original_reference_unchanged=True,
        shared_staging_preserved=True, quality_or_performance_promoted=False)
    for path in [PREP / 'complete_Git_verification_v728.json', output / 'completion.json']:
        with path.open('x') as stream:
            json.dump(result, stream, indent=2)
            stream.write('\n')
    print(json.dumps(result))
    assert result['passed']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
