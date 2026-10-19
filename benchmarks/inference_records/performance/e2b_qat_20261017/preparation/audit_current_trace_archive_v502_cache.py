"""Verify and list the exact closed current-profile evidence for scoped Git retention."""
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import signal
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_P16384_nsys5_fd_v546'
sys.path.insert(0, str(ROOT/'benchmarks'))
from retain_inference import file_digest


if __name__ == '__main__':
    signal.alarm(90)
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    closed = json.loads((PREP/'closed_diagnostic_v546.json').read_text())
    assert closed['diagnostic_only'] and not closed['performance_qualified']
    assert closed['original_whole_window_work_valid'] and closed['same_capture_step_work']['valid']
    run = Path(closed['run'])
    record = BASE/'runs_native_P16384_nsys5_fd_v546'/run.name
    index = json.loads((record/'episode_evidence_index.json').read_text())
    directories, sources, files = set(), set(), set()
    checks = total = 0
    for entry in index['snapshots']:
        manifest = ROOT/entry['manifest']
        assert manifest.is_relative_to(ROOT/'benchmarks/inference_records/episodes/external')
        data = json.loads(manifest.read_text())
        assert data['snapshot_sha256'] == entry['snapshot_sha256']
        assert data['source_directory'] == entry['source_directory']
        assert Path(data['source_directory']).is_relative_to(run)
        sources.add(data['source_directory'])
        directory = manifest.parent
        directories.add(directory)
        expected = {manifest}
        hashes = {name:meta['sha256'] for name,meta in data['files'].items()}
        assert hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest() == data['snapshot_sha256']
        for name, meta in data['files'].items():
            paths = [directory/stored for stored in meta.get('stored_paths',[name])]
            assert all(path.is_relative_to(directory) and not path.is_symlink()
                       and '..' not in path.relative_to(directory).parts for path in paths)
            assert file_digest(paths) == meta['sha256']
            assert sum(path.stat().st_size for path in paths) == meta['bytes']
            expected.update(paths)
            checks += 1
            total += meta['bytes']
        assert expected == {path for path in directory.rglob('*') if path.is_file()}
        files.update(expected)
    attempts = [path.resolve() for path in (run/'prior_attempts').glob('*/*') if path.is_dir()]
    attempts += [path.resolve() for path in (run/'episodes').iterdir() if path.is_dir()]
    missing = [str(path) for path in attempts if str(path) not in sources]
    assert not missing and len(attempts) == index['attempts'] == 1596
    assert len(directories) == index['retained_snapshot_count'] == 3192
    spec = importlib.util.spec_from_file_location('archive_CPU', BASE/'preparation/retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    cpu = archive.retain('adk-e2b-qat-current-profile-closure-CPU-20261019-v546-cache',
                         'runs_current_profile_closure_CPU_v546_cache')
    directories.update((record, BASE/cpu['name'], PREP))
    for directory in (record, BASE/cpu['name'], PREP):
        files.update(path for path in directory.rglob('*') if path.is_file())
    extra = [Path(__file__), BASE/'preparation/audit_current_trace_preview_v502_cache.py',
             BASE/'preparation/audit_current_acceptance_positions_v502_cache.py',
             BASE/'preparation/graph640_fd4096_v502_cache/complete_evidence_git_verification.json']
    files.update(extra)
    output = PREP/'complete_evidence_file_manifest_v502_cache.json'
    files.add(output)
    report = dict(passed=True, attempts=len(attempts), snapshots=3192,
        payload_checks=checks, payload_bytes=total, missing_attempts=missing,
        retained_file_count=len(files), CPU_archive=cpu,
        files=sorted(str(path.relative_to(ROOT)) for path in files),
        scope='All indexed completed/partial profile attempts and content-addressed payload '
              'hashes/sizes independently verified. Only this profile record/preparation/CPU '
              'archive, exact indexed snapshot directories and explicit analysis sources enter '
              'the Git path list. Raw trace/hardware remains on Alex. Diagnostic only; no '
              'performance, full32K, sustained or quality promotion.')
    with output.open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    pathspec = sorted(str(path.relative_to(ROOT)) for path in directories)+[
        str(path.relative_to(ROOT)) for path in extra]
    Path('/tmp/gemma-swe-current-profile-archive-v502-cache').write_bytes(
        b'\0'.join(path.encode() for path in pathspec)+b'\0')
    print(json.dumps({key:report[key] for key in ('passed','attempts','snapshots','payload_checks',
        'payload_bytes','retained_file_count','CPU_archive')}))
