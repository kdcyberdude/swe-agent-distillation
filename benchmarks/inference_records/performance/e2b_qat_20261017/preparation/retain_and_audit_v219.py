"""Mirror retained code/trace evidence to the artifact disk without deleting inputs."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
TARGET = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_trace_evidence_checkpoint_v219')
closed = json.loads((HERE/'native_uni_nsys_v205/closed_audit.json').read_text())
RUN = Path(closed['run'])
audit = SimpleNamespace(RUN=RUN, RECORD=BASE/'runs_native_uni_nsys_v205'/RUN.name)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    previous = json.loads((HERE/'post_profile_evidence_checkpoint_v200.json').read_text())
    manifest = Path(previous['target'])/'manifest.json'
    assert sha(manifest) == previous['manifest_sha256']
    selected = [Path(row['source']) for row in json.loads(manifest.read_text())['files']]
    assert all(p.is_file() for p in selected)
    selected += [Path(__file__), HERE/'trace_checkpoint_job_v219.json', BASE/'README.md']
    selected += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_nsys_probe.py', 'test_inference_adk_qat_nsys_probe.py',
        'inference_adk_qat_nsys_gaps.py', 'test_inference_adk_qat_nsys_gaps.py',
        'inference_adk_qat_graph_dispatch.py', 'test_inference_adk_qat_graph_dispatch.py',
        'inference_adk_qat_graph_worker.py', 'inference_adk_qat_graph_witness.py', 'test_inference_adk_qat_graph_witness.py',
        'inference_adk_qat_mixed_full.py', 'test_inference_adk_qat_mixed_full.py',
        'inference_adk_qat_mixed_full_worker.py', 'inference_adk_qat_mixed_full_witness.py', 'test_inference_adk_qat_mixed_full_witness.py')]
    selected += [HERE/name for name in ('nsys_preflight_v201', 'nsys_preflight_v202', 'nsys_lifetime_v203',
        'nsys_cuda_transport_v204', 'native_uni_nsys_v205', 'native_memory_inventory_v206',
        'nsys_cuda_transport_v207', 'native_runtime_source_v210', 'graph_native_v211',
        'native_v2_source_v216', 'mixed_full_native_v217', 'native_v2_graph_plan_cpu_v218')]
    selected += [HERE/name for name in ('audit_native_uni_nsys_v209.py', 'retain_and_audit_v209.py', 'retain_and_audit_v215.py')]
    selected += [BASE/name for name in ('runs_nsys_transport_v204', 'runs_nsys_transport_v207',
        'runs_nsys_smoke_readout_CPU_v208', 'runs_native_uni_nsys_v205', 'runs_native_uni_nsys_closure_CPU_v209',
        'runs_nsys_capture_interval_CPU_v214', 'runs_native_uni_per_gpu_work_CPU_v215',
        'runs_graph_native_sm120_v211', 'runs_graph_native_sm89_v211')]
    files = sorted({p for source in selected for p in ([source] if source.is_file() else source.rglob('*'))
                    if p.is_file() and not p.is_symlink()})
    TARGET.mkdir(exist_ok=False)
    rows = []
    for source in files:
        relative = source.relative_to(ROOT)
        target = TARGET/relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = sha(source)
        shutil.copyfile(source, target)
        assert sha(target) == before and sha(source) == before
        rows.append(dict(source=str(source), stored_path=str(relative), bytes=source.stat().st_size, sha256=before))
    result = dict(files=rows, count=len(rows), bytes=sum(r['bytes'] for r in rows),
        previous_checkpoint=previous,
        scope='Snapshot through the closed V205/V209/V214/V215 diagnostics and failed V211 model witnesses, plus V217 inputs/recipes and current source. V217 future outcomes and later files are not implied included. '
        'Raw runtime/weights/caches, installed V2 source copies and profiler reports remain on /alex with their original manifests; episode snapshots remain Git-facing with original runtime sources retained. No evidence/input/model/cache deletion or performance/quality promotion.')
    (TARGET/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')
    pointer = dict(target=str(TARGET), manifest_sha256=sha(TARGET/'manifest.json'),
        count=result['count'], bytes=result['bytes'], scope=result['scope'])
    with (HERE/'trace_evidence_checkpoint_v219.json').open('x') as stream:
        stream.write(json.dumps(pointer, indent=2)+'\n')
    print(json.dumps(pointer, indent=2))
