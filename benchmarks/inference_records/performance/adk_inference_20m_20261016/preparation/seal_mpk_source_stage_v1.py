"""Seal CPU source handoffs; never patch or build the live Mirage checkout."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
PREP = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
OWNED = ROOT / 'benchmarks/training_perf/mpk_staging'
UPSTREAM = Path('/alex/gemma_swe_artifacts/mirage_inference_20261015/mirage')
DEST = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/mpk_staging_v1')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    assert not DEST.exists(), 'Never overwrite a sealed source version'
    revision = subprocess.check_output(['git', '-C', str(UPSTREAM), 'rev-parse', 'HEAD'], text=True).strip()
    assert revision == 'f9eb70c254acefc9f3667b2a973d0dcf25471fce'
    handoffs = [PREP / p for p in (
        'mpk_cpu/hardware/source_manifest_v2.json',
        'mpk_cpu/hardware/attention/manifest_v1.json',
        'mpk_cpu/qwen/handoff.json', 'mpk_cpu/qat/handoff.json')]
    verified = {}
    for handoff in handoffs:
        report = read(handoff)
        bindings = report.get('source_sha256', report)
        for name, digest in bindings.items():
            path = Path(name)
            assert sha(path) == digest, str(path)
            verified[path] = digest
        verified[handoff] = sha(handoff)
    e2b = PREP / 'mpk_cpu/e2b/handoff_v1.json'
    report = read(e2b)
    for name in ('decode_graph', 'semantic_fixtures', 'test_decode_graph', 'test_semantic_fixtures'):
        path = OWNED / 'e2b' / (name + '.py')
        assert sha(path) == report[name + '_sha256'], str(path)
        verified[path] = sha(path)
    graph = PREP / 'mpk_cpu/e2b/graph_v1.json'
    for name, digest in read(graph)['source_sha256'].items():
        assert sha(Path(name)) == digest, name
    for path in (e2b, graph):
        verified[path] = sha(path)
    device = PREP / 'mpk_cpu/e2b/device_handoff_v1.json'
    for name, digest in read(device)['files_sha256'].items():
        path = OWNED / 'e2b/device' / name
        assert sha(path) == digest, str(path)
        verified[path] = digest
    verified[device] = sha(device)
    registry = OWNED / 'device_task_registry.json'
    verified[registry] = sha(registry)
    tracked = subprocess.check_output(['git', '-C', str(UPSTREAM), 'ls-files', '-z']).decode().split('\0')
    base, submodules = {}, {}
    for name in filter(None, tracked):
        path = UPSTREAM / name
        if path.is_dir():
            submodules[name] = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        else:
            assert path.is_file(), str(path)
            base[name] = sha(path)
    DEST.mkdir()
    for name, digest in base.items():
        source, target = UPSTREAM / name, DEST / 'upstream' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target) == digest, name
    for path, digest in verified.items():
        target = DEST / 'handoffs' / path.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        assert sha(path) == sha(target) == digest, str(path)
    for name, submodule_revision in submodules.items():
        target = DEST / 'upstream' / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(UPSTREAM / name, target_is_directory=True)
    manifest = dict(version='mpk-stage-v1', state='sealed CPU source bundle; patches not applied, no build/runtime claim',
        upstream_revision=revision, upstream_source_sha256=base,
        upstream_dirty_status=subprocess.check_output(['git', '-C', str(UPSTREAM), 'status', '--short'], text=True),
        readonly_submodule_revisions=submodules,
        sealed_handoff_sha256={str(p): digest for p, digest in verified.items()},
        generated_tokens=0, persistent_GPU_trace=None, GPU_admitted=False)
    output = DEST / 'manifest.json'
    output.write_text(json.dumps(manifest, indent=2) + '\n')
    (PREP / 'mpk_cpu/staging_v1.json').write_text(json.dumps(dict(
        source_snapshot=str(DEST), manifest_sha256=sha(output), tracked_source_files=len(base),
        sealed_handoff_files=len(verified), status=manifest['state'], upstream_mutated=False), indent=2) + '\n')
    print(json.dumps(dict(snapshot=str(DEST), tracked_source_files=len(base), handoff_files=len(verified), manifest_sha256=sha(output))))


if __name__ == '__main__':
    main()
