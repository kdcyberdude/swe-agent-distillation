"""Verify and list the exact closed native-MTP2-screen evidence for scoped Git retention."""
import hashlib
import importlib.util
import json
from pathlib import Path
import resource
import signal
import sys

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'
sys.path.insert(0, str(ROOT/'benchmarks'))
from retain_inference import file_digest


if __name__ == '__main__':
    signal.alarm(90)
    resource.setrlimit(resource.RLIMIT_AS, (512*2**20, 512*2**20))
    closed = json.loads((PREP/'closed_failed_tasks_v502_cache.json').read_text())
    assert not closed['valid_short_screen'] and not closed['sustained_600seconds']
    assert closed['diagnostic_only'] and closed['forensic_task_failure']
    assert not closed['performance_qualified'] and closed['positive_per_gpu_helper_not_run']
    assert not closed['paired_quality_passed'] and not any(closed['campaign_preemptions_by_rank'].values())
    assert not closed['measured_context_failures'] and closed['measured_task_failures']
    assert not closed['full_campaign_context_failures']
    assert closed['metrics']['campaign_task_errors'] > 0
    run = Path(closed['run'])
    record = BASE/'runs_native_MTP2_densegraphs_P32768_mem97_wm3_fd_v502_cache'/run.name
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
    assert not missing and len(attempts) == index['attempts'] == 1637
    assert len(directories) == index['retained_snapshot_count'] == 3274
    spec = importlib.util.spec_from_file_location('archive_CPU', BASE/'preparation/retain_closed_setup_v490.py')
    archive = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(archive)
    cpu = archive.retain('adk-e2b-qat-MTP2-densegraphs-failed-tasks-CPU-20261020-v502-cache',
                         'runs_MTP2_dense_failed_tasks_CPU_v502_cache')
    assert cpu['exit_code'] == 0
    directories.update((record, BASE/cpu['name'], PREP))
    for directory in (record, BASE/cpu['name'], PREP):
        files.update(path for path in directory.rglob('*') if path.is_file())
    files.add(Path(__file__))
    output = PREP/'complete_evidence_file_manifest_v502_cache.json'
    files.add(output)
    report = dict(passed=True, attempts=len(attempts), snapshots=3274,
        payload_checks=checks, payload_bytes=total, missing_attempts=missing,
        retained_file_count=len(files), CPU_archive=cpu,
        files=sorted(str(path.relative_to(ROOT)) for path in files),
        scope='All indexed completed/partial native-MTP2-screen attempts and content-addressed '
              'payload hashes/sizes independently verified. Only this run record/preparation/CPU '
              'archive, exact indexed snapshot directories and this verification source enter '
              'the Git path list. Raw hardware remains on Alex. Failed-task120s diagnostic only; '
              'no equivalent-work speedup, uniformfull32K, sustained or quality promotion.')
    with output.open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    pathspec = sorted(str(path.relative_to(ROOT)) for path in directories)+[str(Path(__file__).relative_to(ROOT))]
    Path('/tmp/gemma-swe-MTP2-dense-failed-archive-v502-cache').write_bytes(
        b'\0'.join(path.encode() for path in pathspec)+b'\0')
    print(json.dumps({key:report[key] for key in ('passed','attempts','snapshots','payload_checks',
        'payload_bytes','retained_file_count','CPU_archive')}))
