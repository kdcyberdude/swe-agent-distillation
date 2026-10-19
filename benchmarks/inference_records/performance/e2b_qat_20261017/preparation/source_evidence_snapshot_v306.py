"""Mirror new capacity reports and conditional MTP4/M32 sources without runtime data."""
import hashlib
import json
from pathlib import Path
import resource
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]
DEST = Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/MTP4_M32_source_and_capacity_evidence_v306')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    directories = [HERE/'mtp4_M32_joint_v301',BASE/'runs_MTP4_mem95_closure_CPU_v292',
        BASE/'runs_mtp4_mem95_uni_v291/20261018T212419Z-c16fb108']
    assert all(d.is_dir() for d in directories)
    sources = [p for d in directories for p in d.rglob('*') if p.is_file()]
    sources += [Path(__file__),BASE/'README.md',HERE/'mtp4_mem95_uni_w480_m120_v291/README.md']
    sources += [HERE/name for name in ('mtp4_graph_shape_readout_v298.py',
        'copy_mtp4_graph_dispatcher_v299.py','mtp4_graph_dispatcher_source_v299.json',
        'copy_mtp4_V2_sources_v300.py','mtp4_V2_static_sources_v300.json',
        'close_MTP4_M32_v304.py','close_capacity_CPU_v305.py')]
    sources += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_mtp_prefill_worker.py','inference_adk_qat_mtp_prefill_cpu.py',
        'inference_adk_qat_mtp_prefill_witness.py')]
    sources = sorted(set(sources))
    assert sum(p.stat().st_size for p in sources)<128*2**20
    DEST.mkdir(exist_ok=False)
    rows = []
    for source in sources:
        target = DEST/source.relative_to(ROOT)
        target.parent.mkdir(parents=True,exist_ok=True)
        digest = sha(source)
        shutil.copyfile(source,target)
        assert target.stat().st_size==source.stat().st_size and sha(target)==digest
        rows.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    manifest = DEST/'manifest.json'
    manifest.write_text(json.dumps(dict(files=rows,
        scope='Closed V291/V292 reports with original exit1 preserved, source/retention indexes and conditional MTP4/M32 CPU/GPU source evidence. No raw model weights, reference/oracle tensors, runtime MAP/workspace, hardware database, cache or credentials selected. Prior snapshots/originals preserved. CPU302 outcome and GPU303 results are not implied.'),indent=2)+'\n')
    result = dict(passed=True,files=len(rows),bytes=sum(r['bytes'] for r in rows),
        destination=str(DEST),manifest_sha256=sha(manifest))
    with (HERE/'source_evidence_snapshot_v306.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
