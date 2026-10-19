"""Back up the closed joint ADK and five-query source/evidence cohorts."""
import hashlib
import json
from pathlib import Path
import resource
import shutil

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
ROOT=HERE.parents[4]
DEST=Path('/alex/gemma_swe_artifacts/adk_e2b_qat_32k_20261017/closed_MTP4_M32_query5_evidence_v318')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__=='__main__':
    resource.setrlimit(resource.RLIMIT_AS,(256*2**20,256*2**20))
    directories=[HERE/'mtp4_M32_joint_v301',HERE/'mtp4_M32_mem95_state15_v312',HERE/'query5_M32_v315',
        BASE/'runs_MTP4_M32_joint_installers_CPU_v302',BASE/'runs_MTP4_M32_closure_CPU_v313',
        BASE/'runs_query5_closure_CPU_v316',
        BASE/'runs_mtp4_M32_mem95_state15_v312/20261018T225056Z-34314951']
    directories += [BASE/f'runs_MTP4_M32_paired_{arch}_v309' for arch in ('sm120','sm89')]
    directories += [BASE/f'runs_query5_M32_{arch}_v315' for arch in ('sm120','sm89')]
    assert all(d.is_dir() for d in directories)
    sources=[p for d in directories for p in d.rglob('*') if p.is_file()]
    sources += [Path(__file__),BASE/'README.md',*[HERE/name for name in (
        'close_MTP4_M32_v310.py','close_joint_CPU_v311.py','retain_and_audit_v313.py',
        'retain_and_audit_v314.py','close_query5_v316.py','close_query5_CPU_v317.py')]]
    sources += [ROOT/'benchmarks/training_perf'/name for name in (
        'inference_adk_qat_mtp_prefill_worker.py','inference_adk_qat_mtp_prefill_cpu.py',
        'inference_adk_qat_mtp_prefill_witness.py','inference_adk_qat_query5_tile.py',
        'inference_adk_qat_query5_probe.py','test_inference_adk_qat_query5_tile.py',
        'inference_adk_qat_query5_closure.py')]
    sources=sorted(set(sources))
    assert sum(p.stat().st_size for p in sources)<512*2**20
    DEST.mkdir(exist_ok=False)
    rows=[]
    for source in sources:
        target=DEST/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
        digest=sha(source);shutil.copyfile(source,target)
        assert target.stat().st_size==source.stat().st_size and sha(target)==digest
        rows.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    manifest=DEST/'manifest.json'
    manifest.write_text(json.dumps(dict(files=rows,
        scope='Closed CPU302/GPU309/V310 evidence, V312 ADK and CPU313/314 reports including the original warm-up failure, and both GPU315/CPU316 numerical/timing outcomes plus CPU317 retention. Source/configuration and retained BF16 samples only. No weights, raw MAP/workspaces/caches, credentials or FP64 oracle/reference tensors. Older snapshots/originals preserved.'),indent=2)+'\n')
    result=dict(passed=True,files=len(rows),bytes=sum(r['bytes'] for r in rows),destination=str(DEST),manifest_sha256=sha(manifest))
    with (HERE/'source_evidence_snapshot_v318.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result))
