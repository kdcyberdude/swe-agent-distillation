"""Close current native120 hardware/work with separately retained exact numerics."""
import json
from pathlib import Path
import runpy
import traceback

from prepare_partition import ROOT,HERE,PERF,sha,save
from partial_prefill_canary_audit import audit_phase
from MTP4_pairs_warmed_native_audit import analyze_native
from audit_MTP4_lanes12 import cache_choices
from audit_partition import collector_closure
from inference_adk_31b_partial_prefill_warmed import retained as retained_numerics
from partial_prefill_warmed_discarded_audit import audit_discarded
from MTP4_pairs_CPU_protocol_audit_v2 import protocol

LABEL = 'adk-31b-partial-prefill-warmed600-20261019-v1'


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    spec_path = HERE/'partial_prefill_warmed_spec_v1.json'; assert sha(spec_path) == manifest['source_sha256'][str(spec_path)]
    spec = json.loads(spec_path.read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    location = job/'worker/campaign_location.json'
    attempts = sorted((Path(spec['prepared'])/'runs').glob('*'))
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else attempts[0] if len(attempts) == 1 else None
    report = dict(closed=True,receipt=receipt,run=str(run),warmed_partial_prefill_native_qualified=False,
        full_quality_qualified=False,native_task_quality_qualified=False,sustained_50pct_qualified=False,
        matched_whole_job_gain_qualified=False,promoted=False)
    try:
        assert run is not None and not (run/'natural_pipeline').exists()
        report['retained_numerics'] = retained_numerics(spec)
        assert json.loads((run/'retained_pair_numerics.json').read_text()) == report['retained_numerics']
        report['fresh_public_canary'] = audit_phase(job,run,spec,receipt['exit_code'],receipt['timed_out'])
        report['cache_choices'] = cache_choices(run,spec)
        report['discarded_draft_work']=audit_discarded(run,spec)
        before,after=[json.loads((run/'native_cpu_feedback'/(edge+'.json')).read_text()) for edge in ('before','after')]
        assert all(row['enabled'] is True for row in before) and all(row['enabled'] is False for row in after)
        report['native_CPU_feedback_protocol']=protocol(before,after)
        expected='3526c1274814cc602af93ab616acc1a880b019729c294bd4a2088f7da46f6499'
        for edge in ('before','after'):
            rows=json.loads((run/('value_columns_'+edge+'.json')).read_text())['results']
            assert len(rows)==6 and {row['rank'] for row in rows}==set(range(6))
            assert all(row['installed'] and row['native_delegate'] and row['fixed_for_entire_engine']
                and row['value_parts']==4 and row['candidate_kernel_source_sha256']==expected for row in rows)
            if edge=='after':assert all(row['selected_host_launches']>0 and any(shape[2]==2 for shape in row['selected_shapes']) for row in rows)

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
        report['warmed_partial_prefill_native_qualified'] = bool(receipt['exit_code'] == 0 and not receipt['timed_out']
            and report['fresh_public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['native_diagnostic']['qualified'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error); report['audit_traceback'] = traceback.format_exc()
    report['auditor_sources_sha256'] = {str(path):sha(path) for path in (Path(__file__).resolve(),HERE/'partial_prefill_warmed_discarded_audit.py',HERE/'partial_prefill_canary_audit.py',HERE/'MTP4_pairs_warmed_native_audit.py',HERE/'MTP4_pairs_CPU_protocol_audit_v2.py')}
    save(HERE/'partial_prefill_warmed_closed_audit_v1.json',report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'partial_prefill_warmed600_v1/queue')
    if run is not None: retain(run,HERE.parent/'partial_prefill_warmed600_v1/run')
    print(json.dumps(dict(closed=True,qualified=report['warmed_partial_prefill_native_qualified'],failure=report.get('audit_failure'),run=str(run))))


if __name__ == '__main__': audit()
