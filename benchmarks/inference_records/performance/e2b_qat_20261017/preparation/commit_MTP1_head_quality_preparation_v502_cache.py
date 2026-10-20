"""Freeze and byte-verify the predeclared FP32-head full-quality pair."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
CODE = ROOT / 'benchmarks/training_perf'
PLAN = HERE / 'MTP1_head_FP32_quality_goal45_v502_cache'
PREPS = [HERE / name for name in ('quality_native_AA_head_FP32_goal45_v502_cache',
    'quality_MTP1_head_FP32_mem96_goal45_v502_cache')]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main(output):
    output.mkdir(parents=True)
    for prep in PREPS:
        for name in ('job.json', 'audit_job.json'):
            recipe = json.loads((prep / name).read_text())
            for filename, expected in recipe['source_sha256'].items():
                assert sha(Path(filename)) == expected, filename
    sources = [Path(__file__), HERE / 'prepare_MTP1_head_FP32_quality_goal45_v502_cache.py',
        HERE / 'MTP1_head_canonical_route_v502_cache/complete_model_git_verification.json',
        *[CODE / name for name in ('inference_adk_qat_mtp1_head_quality_energy.py',
            'inference_adk_qat_mtp1_head_quality_audit.py', 'test_inference_adk_qat_mtp1_head_quality_energy.py',
            'test_inference_adk_qat_mtp1_head_quality_audit.py', 'inference_adk_qat_mtp1_head_quality_freeze.py')]]
    files = set(sources)
    for directory in [PLAN, *PREPS]:
        for path in directory.rglob('*'):
            if path.is_file():
                assert not path.is_symlink() and path.stat().st_size <= 64 * 2**20
                files.add(path)
    manifest = PLAN / 'prospective_commit_manifest.json'
    files.add(manifest)
    with manifest.open('x') as stream:
        json.dump(dict(passed=True, files=sorted(str(p.relative_to(ROOT)) for p in files),
            scope='Predeclared fresh native A/A and native MTP1 FP32-head/memory96 full-quality '
                  'recipes, original fixed1501 corpus/floors/sampling/APC/grader/energy scope, '
                  'committed model-witness binding, eleven CPU controls and independent closures. '
                  'No benchmark generation, quality or MFU qualification.'), stream, indent=2)
        stream.write('\n')
    assert not (ROOT / '.git/index.lock').exists(), 'Preserve another Git writer'
    pathspec = output / 'exact_paths.nul'
    pathspec.write_bytes(b'\0'.join(str(p.relative_to(ROOT)).encode() for p in sorted(files)) + b'\0')
    ignored = subprocess.run(['git', 'check-ignore', '-z', '--stdin'], input=pathspec.read_bytes(),
        stdout=subprocess.PIPE, cwd=ROOT)
    assert ignored.returncode in (0, 1) and not ignored.stdout, ignored.stdout.decode(errors='replace')
    git = ['git', '-c', 'core.compression=1', '-c', 'pack.threads=1', '-c', 'gc.auto=0', '-c', 'maintenance.auto=false']
    subprocess.run(git + ['add', '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'], cwd=ROOT, check=True)
    subprocess.run(git + ['commit', '--quiet', '--only', '-m', 'Freeze full original-corpus MTP1 FP32-head quality pair',
        '--pathspec-from-file=' + str(pathspec), '--pathspec-file-nul'], cwd=ROOT, check=True)
    revision = subprocess.check_output(['git', 'log', '-1', '--format=%H', '--', str(manifest)], cwd=ROOT, text=True).strip()
    raw = subprocess.check_output(['git', 'ls-tree', '-r', '-l', '-z', revision, '--',
        *map(str, [PLAN, *PREPS, *sources])], cwd=ROOT)
    wanted = {str(p.relative_to(ROOT)) for p in files}
    found = {}
    for row in raw.split(b'\0'):
        if not row:
            continue
        header, name = row.split(b'\t', 1)
        name = name.decode()
        if name in wanted:
            mode, kind, oid, size = header.split()
            assert kind == b'blob' and mode in (b'100644', b'100755')
            found[name] = (oid, int(size))
    assert set(found) == wanted, sorted(wanted - set(found))
    for name, (oid, size) in found.items():
        data = (ROOT / name).read_bytes()
        assert len(data) == size
        assert hashlib.sha1(b'blob ' + str(size).encode() + b'\0' + data).hexdigest().encode() == oid, name
    report = dict(passed=True, commit=revision, files=len(files), bytes=sum(size for _, size in found.values()),
        all_current_bytes_match_committed_blobs=True, four_recipes_source_pins_verified=True,
        GPU_jobs_submitted=False, quality_qualified=False, sustained45_qualified=False)
    for path in (PLAN / 'prospective_git_verification.json', output / 'completion.json'):
        with path.open('x') as stream:
            stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    main(parser.parse_args().output)
