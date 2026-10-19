"""Retain the completed V289 invalid-ledger audit without promoting V281."""
import hashlib
import json
from pathlib import Path
import runpy
import shutil

HERE = Path(__file__).resolve().parent
BASE = HERE.parent
ROOT = HERE.parents[4]


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    recipe = json.loads((HERE/'mtp4_uni_w480_m120_v281/invalid_closure_job_v289.json').read_text())
    record = BASE/'runs_MTP4_invalid_ledger_closure_CPU_v289'
    retain = runpy.run_path(str(HERE/'close_native_screens_v240.py'))['retain']
    count, receipt = retain(recipe['label'],record)
    original = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/recipe['label']
    pairs = [(original/n,record/n) for n in ('job.json','launch.json','receipt.json','log.txt')]
    pairs += [(p,record/'source_snapshots'/p.relative_to(original/'sources'))
              for p in (original/'sources').rglob('*') if p.is_file()]
    pairs += [(p,record/'worker'/p.relative_to(original/'worker'))
              for p in (original/'worker').rglob('*') if p.is_file()]
    report = HERE/'mtp4_uni_w480_m120_v281/invalid_ledger_audit_v288.json'
    shutil.copyfile(report,record/'invalid_ledger_audit_v288.json')
    pairs.append((report,record/'invalid_ledger_audit_v288.json'))
    files = []
    for source, target in pairs:
        digest = sha(source)
        assert target.stat().st_size == source.stat().st_size and sha(target) == digest
        files.append(dict(source=str(source),copy=str(target),bytes=source.stat().st_size,sha256=digest))
    closed = json.loads(report.read_text())
    assert not closed['step_work_valid'] and not closed['performance_claim_qualified']
    assert closed['invalid_request_records'] == 1408 and not closed['valid_short_screen']
    episodes = closed['episode_evidence_index']
    assert episodes['attempts'] == 1466 and episodes['retained_snapshot_count'] == 2932
    result = dict(retention_passed=True,source_pins_verified=count,receipt=receipt,files=files,
        original_step_work_valid=False,performance_claim_qualified=False,
        original_run_source_pins=closed['source_pins_verified'],
        hardware_artifacts_verified=closed['hardware_artifacts_verified'],
        attempts=episodes['attempts'],retained_snapshots=episodes['retained_snapshot_count'],
        scope='Byte-exact CPU closure/queue/source/worker retention. Original V281 ledger remains INVALID; no best-result, MFU, accuracy or sustained qualification.')
    with (record/'retention_audit_v295.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(retention_passed=True,source_pins=count,files=len(files),
        attempts=result['attempts'],original_step_work_valid=False)))
