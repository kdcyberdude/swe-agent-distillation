"""Retain the first numerical failure or qualify only the bounded model screen."""
import json
from pathlib import Path
import runpy
import traceback

from prepare_partition import ROOT,HERE,PERF,sha,save
from MTP4_attention_canary_audit import audit_phase
from MTP4_cached_isolated_history_work_audit import analyze_native as frozen_audit
from audit_MTP4_lanes12 import cache_choices
from audit_long_context_v2 import frozen

LABEL = 'adk-31b-MTP4-attention-screen-20261019-v2'


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text()); manifest = json.loads((job/'job.json').read_text())
    path = HERE/'MTP4_attention_screen_spec_v2.json'
    assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else None
    report = dict(closed=True,receipt=receipt,run=str(run),bounded_model_screen_qualified=False,
        native_actor_executed=False,full_quality_qualified=False,native_task_quality_qualified=False,
        sustained_50pct_qualified=False,performance_gain_qualified=False,promoted=False)
    try:
        assert run is not None
        report['public_canary'] = audit_phase(job,run,spec,receipt['exit_code'],receipt['timed_out'])
        report['frozen_histories'] = frozen_audit(job,run,spec)
        reference = Path(spec['cache_pinned_frozen_reference'])
        assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
        left = json.loads(reference.read_text())['responses']
        right = json.loads((run/'natural_pipeline/serial_before.json').read_text())['responses']
        assert len(left) == len(right) == 6 and all(frozen(a,b) and all(
            a['reply']['choices'][0][k] == b['reply']['choices'][0][k] for k in ('text','finish_reason'))
            for a,b in zip(left,right,strict=True))
        report['cross_configuration_frozen_passed'] = True
        report['cache_choices'] = cache_choices(run,spec)
        args = json.loads((run/'server_config.json').read_text())['vllm_extra_args']
        assert '--profiler-config' not in args
        assert args[args.index('--worker-extension-cls')+1] == 'inference_31b_mtp4_attention_worker.AttentionMTP4Witness'
        witness = json.loads((run/'attention_after_witness.json').read_text())['results']
        assert {r['rank'] for r in witness} == set(range(6)) and all(r['installed'] and r['native_delegate']
            and r['kernel_bodies_unchanged'] and r['selected_host_launches'] > 0 for r in witness)
        report['attention_witness'] = witness
        report['bounded_model_screen_qualified'] = bool(report['public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['frozen_histories']['qualified'] and receipt['exit_code'] == 0 and not receipt['timed_out'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
        report['audit_traceback'] = traceback.format_exc()
    dependencies = [Path(__file__).resolve(),HERE/'MTP4_attention_canary_audit.py',
        HERE/'MTP4_cached_isolated_history_work_audit.py',HERE/'audit_MTP4_lanes12.py',
        PERF/'inference_31b_mtp4_attention_worker.py',PERF/'inference_adk_31b_mtp4_attention_screen.py']
    report['auditor_sources_sha256'] = {str(p):sha(p) for p in dependencies}
    for p in dependencies:
        target = HERE/'audit_sources'/(sha(p)+'.py')
        if target.exists(): assert target.read_bytes() == p.read_bytes()
        else: target.write_bytes(p.read_bytes())
    save(HERE/'MTP4_attention_screen_closed_audit_v2.json',report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'MTP4_attention_screen_v2/queue')
    if run is not None: retain(run,HERE.parent/'MTP4_attention_screen_v2/run')
    print(json.dumps(dict(closed=True,qualified=report['bounded_model_screen_qualified'],failure=report.get('audit_failure'),run=str(run))))


if __name__ == '__main__': audit()
