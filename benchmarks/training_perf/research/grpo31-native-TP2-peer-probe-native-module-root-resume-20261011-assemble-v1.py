"""Build a fresh bounded native pair diagnostic from the frozen source review."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'
Q = 'grpo31-native-TP2-peer-probe-native-module-root-resume-20261011-'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def save(path, data):
    with path.open('x') as handle:
        json.dump(data, handle, indent=2, allow_nan=False)
        handle.write('\n')
    path.chmod(0o444)
    return ref(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', action='store_true')
    args = parser.parse_args()
    if not args.build:
        print('{"default_off":true,"actions":0}')
        return
    prep_path = H/(P+'preparation-v4.json')
    prep = json.loads(prep_path.read_bytes())
    independent_path = H/(P+'review-v4.json')
    independent = json.loads(independent_path.read_bytes())
    assert independent['source_review_passed'] and independent['blockers'] == []
    assert independent['preparation'] == ref(prep_path)
    registry = prep['source_sha256']
    assert len(registry) == 66 and sum(r['bytes'] for r in registry.values()) < 64*2**20
    for name, wanted in registry.items():
        path = Path(name)
        assert path == path.resolve() and path.stat().st_size <= 32*2**20
        actual = ref(path)
        assert {k: actual[k] for k in ('bytes', 'sha256')} == wanted, name
    libs_path = H/'grpo31-native-TP2-peer-probe-root-resume-20261011-library-authority-v1.json'
    libs = json.loads(libs_path.read_bytes())
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    assert libs['passed'] and libs['boot_id'] == boot
    for item in libs['libraries'].values():
        s = Path(item['path']).stat()
        assert [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns] == item['stat']
    libs['job_label'] = prep['job_label']
    libs['retained_library_hash_authority'] = ref(libs_path)
    library_ref = save(H/(Q+'library-authority-v1.json'), libs)
    review_path = H/(Q+'source-review-v2.json')
    review = dict(
        source_review_passed=True, blockers=[], preparation=ref(prep_path),
        reviewed_source_sha256=registry, independent_review=ref(independent_path),
        source_bytes=sum(r['bytes'] for r in registry.values()),
        current_library_stats_verified=True, source_only=True,
        actual_native_visibility_qualified=False, optional_binary_closure_held=True,
        created_utc=datetime.now(timezone.utc).isoformat())
    if review_path.exists():
        previous = json.loads(review_path.read_bytes())
        review['created_utc'] = previous['created_utc']
        assert review == previous
        review_ref = ref(review_path)
    else:
        review_ref = save(review_path, review)
    pid = 5383
    ticks = int(Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19])
    config_ref = save(H/(Q+'config-v1.json'), dict(
        preparation=ref(prep_path), worker=independent['worker'],
        libraries=library_ref, source_review=review_ref,
        boot_id=boot, graphics_owners=[dict(pid=pid, start_ticks=ticks)]))
    launcher = H/(P+'launch-v1.py')
    assert ref(launcher) == independent['launcher']
    sources = {name: item['sha256'] for name, item in registry.items()
               if Path(name).is_relative_to(ROOT)}
    for path in (prep_path, independent_path, libs_path, Path(library_ref['path']), Path(review_ref['path']),
                 Path(config_ref['path']), launcher, Path(__file__).resolve()):
        sources[str(path)] = ref(path)['sha256']
    manifest = dict(label=prep['job_label'], kind='diagnostic', gpus=[0, 1],
        cpu_threads=4, worker_threads=1, max_ram_gib=4, timeout_seconds=45,
        max_gpu_memory_mib={'0': 1024, '1': 1024}, artifacts_max_bytes=2*2**20,
        decision='Resolve native TP2 GPU IPC/NCCL eager and graph visibility before model sharding; no model or speed qualification.',
        command=['/usr/bin/python3', str(launcher), '--run', '--config', config_ref['path'],
                 '--config-sha256', config_ref['sha256'], '--output', '{output}'],
        source_sha256=sources)
    manifest_ref = save(H/(Q+'queue-v1.json'), manifest)
    print(json.dumps(dict(manifest=manifest_ref, sources=len(sources),
                         external_primary_sources_pinned_by_worker=3)))


if __name__ == '__main__':
    main()
