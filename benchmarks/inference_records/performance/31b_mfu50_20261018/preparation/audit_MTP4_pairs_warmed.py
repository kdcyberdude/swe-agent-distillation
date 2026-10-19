"""Close current native120 hardware/work with separately retained exact numerics."""
import json
from pathlib import Path
import runpy
import traceback

from prepare_partition import ROOT,HERE,PERF,sha,save
from MTP4_decode_pairs_canary_audit import audit_phase
from MTP4_pairs_warmed_native_audit import analyze_native
from audit_MTP4_lanes12 import cache_choices
from audit_partition import collector_closure
from inference_adk_31b_mtp4_pairs_native import retained_numerics

LABEL = 'adk-31b-MTP4-pairs-warmed600-20261019-v1'


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    spec_path = HERE/'MTP4_pairs_warmed_spec_v1.json'; assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    spec = json.loads(spec_path.read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    location = job/'worker/campaign_location.json'
    attempts = sorted((Path(spec['prepared'])/'runs').glob('*'))
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else attempts[0] if len(attempts) == 1 else None
    report = dict(closed=True,receipt=receipt,run=str(run),warmed_native_pairs_qualified=False,
        full_quality_qualified=False,native_task_quality_qualified=False,sustained_50pct_qualified=False,
        matched_whole_job_gain_qualified=False,promoted=False)
    try:
        assert run is not None and not (run/'natural_pipeline').exists()
        report['retained_numerics'] = retained_numerics(spec)
        assert json.loads((run/'retained_pair_numerics.json').read_text()) == report['retained_numerics']
        report['fresh_public_canary'] = audit_phase(job,run,spec,receipt['exit_code'],receipt['timed_out'])
        report['cache_choices'] = cache_choices(run,spec)
        for edge in ('before','after'):
            memory = json.loads((run/'native_mtp4_lanes12'/(edge+'_KV.json')).read_text())['results']
            assert {r['rank'] for r in memory} == set(range(6)) and all(r['max_requests'] == 12
                and r['capacity'] == 2048 and r['max_in_flight_tokens'] == 14336
                and not r['hybrid_disabled'] and r['num_blocks'] > 0 for r in memory)
        steps = [json.loads(l) for l in (run/'request_pipeline_steps.jsonl').read_text().splitlines()]
        native = [s for s in steps if s['phase'] == 'MTP4_native_ADK12']
        pairs = [s for s in native if len(s['scheduled']) == 2]
        assert pairs and all(sorted(s['scheduled'].values()) == [5,5] for s in pairs)
        assert all(s['consecutive_coalesced_empty_steps'] <= 5 and (not s['coalesced_empty'] or not s['total_tokens']) for s in native)
        report['native_pair_batches'] = len(pairs)
        report['native_forced_empty_alignment_steps'] = sum(s['coalesced_empty'] for s in native)
        report['maximum_actual_native_running_requests'] = max(s['running'] for s in native)
        report['native_diagnostic'] = analyze_native(job,run,spec)
        report['collector_closure'] = collector_closure(run/'performance')
        report['warmed_native_pairs_qualified'] = bool(receipt['exit_code'] == 0 and not receipt['timed_out']
            and report['fresh_public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['native_diagnostic']['qualified'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error); report['audit_traceback'] = traceback.format_exc()
    report['auditor_source_sha256'] = sha(Path(__file__).resolve())
    save(HERE/'MTP4_pairs_warmed_closed_audit_v1.json',report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'MTP4_pairs_warmed600_v1/queue')
    if run is not None: retain(run,HERE.parent/'MTP4_pairs_warmed600_v1/run')
    print(json.dumps(dict(closed=True,qualified=report['warmed_native_pairs_qualified'],failure=report.get('audit_failure'),run=str(run))))


if __name__ == '__main__': audit()
