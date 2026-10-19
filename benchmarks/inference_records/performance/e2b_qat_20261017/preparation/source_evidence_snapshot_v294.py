"""Mirror a bounded explicit selection of new MTP4/Humming evidence to Alex."""
import hashlib
import json
from pathlib import Path
import resource
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/mtp4_humming_closed_source_evidence_v294')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    directories = [
        *[HERE/name for name in ('mtp4_native_v279','mtp4_uni_w480_m120_v281',
            'mtp4_mem95_uni_w480_m120_v291','humming_projection_v273','native_preemption_failed_v290')],
        *[BASE/name for name in ('runs_MTP4_committed_positions_sm120_v279',
            'runs_MTP4_committed_positions_sm89_v279','runs_MTP4_screen_queue_v287',
            'runs_humming_projection_closure_CPU_v278','runs_humming_projection_closure_CPU_v282',
            'runs_humming_projection_closure_CPU_v284','runs_humming_projection_sm120_v273',
            'runs_humming_projection_sm89_v273')],
    ]
    sources = [Path(__file__),BASE/'README.md']
    sources += [p for d in directories for p in d.rglob('*') if p.is_file()]
    sources += [HERE/name for name in ('close_mtp4_positions_v280.py','retain_closed_mtp4_humming_v287.py',
        'prepare_invalid_mtp4_audit_v288.py','native_preemption_readout_v290.py',
        'retain_and_audit_v285.py','retain_and_audit_v286.py','retain_and_audit_v288.py',
        'retain_and_audit_v292.py','retain_and_audit_v293.py','close_humming_projection_v275.py')]
    sources += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_mtp_scheduler.py','inference_adk_qat_mtp_compatibility.py',
        'inference_adk_qat_mtp_positions_witness.py','inference_adk_qat_mtp4_positions_witness.py',
        'inference_adk_qat_mtp_adk.py','inference_adk_qat_mtp4_adk.py',
        'inference_adk_qat_humming_probe.py','inference_adk_qat_humming_closure.py',
        'test_inference_adk_qat_mtp_scheduler.py','test_inference_adk_qat_mtp_compatibility.py',
        'test_inference_adk_qat_mtp_positions_witness.py','test_inference_adk_qat_mtp_adk.py',
        'test_inference_adk_qat_humming_probe.py')]
    DEST.mkdir(exist_ok=False)
    rows = []
    for source in sorted(set(sources)):
        assert source.is_file()
        relative = source.relative_to(ROOT)
        target = DEST/relative
        target.parent.mkdir(parents=True,exist_ok=True)
        digest = sha(source)
        shutil.copyfile(source,target)
        assert target.stat().st_size == source.stat().st_size and sha(target) == digest
        rows.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    manifest = DEST/'manifest.json'
    manifest.write_text(json.dumps(dict(files=rows,
        scope='Explicit closed/new source and evidence selection only. Raw live workspaces, MAPs, model weights, FP64 oracle/reference inputs, caches and credentials are not selected. Original files and prior evidence snapshots remain intact.'),indent=2)+'\n')
    result = dict(passed=True,files=len(rows),bytes=sum(r['bytes'] for r in rows),
        destination=str(DEST),manifest_sha256=sha(manifest))
    with (HERE/'source_evidence_snapshot_v294.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
