"""Mirror retained code/trace evidence to the artifact disk without deleting inputs."""
import hashlib
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
BASE = HERE.parent
TARGET = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/native_evidence_checkpoint_v259')
closed = json.loads((HERE/'native_uni_nsys_v205/closed_audit.json').read_text())
RUN = Path(closed['run'])
audit = SimpleNamespace(RUN=RUN, RECORD=BASE/'runs_native_uni_nsys_v205'/RUN.name)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


if __name__ == '__main__':
    previous = json.loads((HERE/'current_evidence_checkpoint_v245.json').read_text())
    manifest = Path(previous['target'])/'manifest.json'
    assert sha(manifest) == previous['manifest_sha256']
    selected = [Path(row['source']) for row in json.loads(manifest.read_text())['files']]
    assert all(p.is_file() for p in selected)
    selected += [Path(__file__), HERE/'checkpoint_job_v259.json', BASE/'README.md', BASE/'.gitignore']
    selected += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_graph_repeat.py', 'test_inference_adk_qat_graph_repeat.py',
        'inference_adk_qat_mixed_full_inproc_witness.py', 'test_inference_adk_qat_mixed_full_inproc_witness.py',
        'inference_adk_qat_decode_segments_probe.py', 'test_inference_adk_qat_decode_segments_probe.py',
        'inference_adk_qat_assistant_download.py', 'inference_adk_qat_assistant_audit.py',
        'test_inference_adk_qat_assistant_audit.py', 'inference_adk_qat_mtp_compatibility.py',
        'inference_adk_qat_mtp_worker.py', 'test_inference_adk_qat_mtp_compatibility.py')]
    selected += [HERE/name for name in (
        'mixed_full_native_v217', 'native_v2_graph_paths_cpu_v222', 'native_attention_source_v222',
        'mixed_full_native_v223', 'native_v2_graph_paths_cpu_v225', 'mixed_full_native_v226',
        'mixed_full_uni_w480_m120_v229', 'native_graph_repeat_v230', 'global_decode_segments_v232',
        'native_repro_source_v233', 'mixed_full_inproc_v236', 'gemma4_mtp_assistant_v237',
        'mtp_native_compat_v242')]
    selected += [HERE/name for name in (
        'close_mixed_full_v220.py', 'close_mixed_full_v224.py', 'close_mixed_full_v227.py',
        'retain_and_audit_v231.py', 'retain_and_audit_v235.py', 'close_mixed_full_inproc_v239.py',
        'close_native_screens_v240_initial.py', 'close_native_screens_v240.py')]
    selected += [BASE/name for name in (
        'runs_mixed_full_native_sm120_v217', 'runs_mixed_full_native_sm89_v217',
        'runs_mixed_full_native_sm120_v223', 'runs_mixed_full_native_sm89_v223',
        'runs_mixed_full_native_sm120_v226', 'runs_mixed_full_native_sm89_v226',
        'runs_native_graph_repeat_sm120_v230', 'runs_native_graph_repeat_sm89_v230',
        'runs_native_uni_same_capture_work_CPU_v231', 'runs_native_uni_same_capture_work_CPU_v235',
        'runs_global_decode_segments_sm120_v232', 'runs_global_decode_segments_sm89_v232',
        'runs_mixed_full_inproc_sm120_v236', 'runs_mixed_full_inproc_sm89_v236',
        'runs_MTP_assistant_download_CPU_v238', 'runs_MTP_effective_token_ID_CPU_v244')]
    selected += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_mtp_scheduler.py', 'test_inference_adk_qat_mtp_scheduler.py',
        'inference_adk_qat_mtp_positions_witness.py', 'test_inference_adk_qat_mtp_positions_witness.py',
        'inference_adk_qat_mtp_adk.py', 'test_inference_adk_qat_mtp_adk.py',
        'inference_adk_qat_mtp_metrics.py', 'test_inference_adk_qat_mtp_metrics.py')]
    selected += [HERE/name for name in (
        'native_mtp_source_v246', 'mtp_committed_positions_v248',
        'mtp_committed_positions_v251', 'mtp_uni_w480_m120_v253', 'mtp_committed_positions_v255')]
    selected += [HERE/name for name in (
        'close_mtp_positions_v252.py', 'close_mtp_positions_v256.py',
        'retain_and_audit_v258.py', 'mtp_closed_audit_job_v258.json', 'mtp_metrics_CPU_regression_v258.json')]
    selected += [BASE/name for name in (
        'runs_MTP_native_compat_sm120_v242', 'runs_MTP_native_compat_sm89_v242',
        'runs_MTP_committed_positions_sm120_v251', 'runs_MTP_committed_positions_sm89_v251',
        'runs_MTP_committed_positions_sm120_v255', 'runs_MTP_committed_positions_sm89_v255')]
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
        scope='Snapshot of selected source/preparation and closed native MTP compatibility/accounting evidence through V255, plus the queued V253 ADK recipe and source-only V258 CPU audit. '
        'Historical V219/V245 remain intact and referenced. Future V253 performance outcomes are not implied; only actual per-file manifest contents are backed up. '
        'Raw model weights, runtime caches, installed-library source copies and profiler reports stay on Alex; no deletion or quality/performance promotion.')
    (TARGET/'manifest.json').write_text(json.dumps(result, indent=2)+'\n')
    pointer = dict(target=str(TARGET), manifest_sha256=sha(TARGET/'manifest.json'),
        count=result['count'], bytes=result['bytes'], scope=result['scope'])
    with (HERE/'current_evidence_checkpoint_v259.json').open('x') as stream:
        stream.write(json.dumps(pointer, indent=2)+'\n')
    print(json.dumps(pointer, indent=2))
