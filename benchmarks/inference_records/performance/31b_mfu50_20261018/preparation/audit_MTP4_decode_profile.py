"""Close the MTP4 CUDA capture without crediting profiled timing as a speedup."""
from collections import Counter
import json
from pathlib import Path
import runpy
import sqlite3
import traceback

from prepare_partition import ROOT, HERE, PERF, sha, save
from MTP4_decode_profile_canary_audit import audit_phase
from MTP4_cached_isolated_history_work_audit import analyze_native as frozen_audit
from audit_MTP4_lanes12 import cache_choices
from audit_long_context_v2 import frozen

LABEL = 'adk-31b-MTP4-decode-profile-20261019-v1'


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text())
    manifest = json.loads((job/'job.json').read_text())
    path = HERE/'MTP4_decode_profile_spec_v1.json'
    assert sha(path) == manifest['source_sha256'][str(path)]
    spec = json.loads(path.read_text())
    for digest in manifest['source_sha256'].values(): assert sha(job/'sources'/digest) == digest
    attempts = sorted((Path(spec['prepared'])/'runs').glob('*'))
    location = job/'worker/campaign_location.json'
    run = Path(json.loads(location.read_text())['directory']) if location.exists() else attempts[0] if len(attempts) == 1 else None
    report = dict(closed=True, receipt=receipt, run=str(run), diagnostic_profile_capture_qualified=False,
        native_actor_executed=False, full_quality_qualified=False, native_task_quality_qualified=False,
        sustained_50pct_qualified=False, performance_gain_qualified=False, promoted=False)
    try:
        assert run is not None
        report['public_canary'] = audit_phase(job, run, spec, receipt['exit_code'], receipt['timed_out'])
        report['frozen_histories'] = frozen_audit(job, run, spec)
        reference = Path(spec['cache_pinned_frozen_reference'])
        assert sha(reference) == spec['cache_pinned_frozen_reference_sha256']
        left = json.loads(reference.read_text())['responses']
        right = json.loads((run/'natural_pipeline/serial_before.json').read_text())['responses']
        assert len(left) == len(right) == 6 and all(frozen(a,b) and all(
            a['reply']['choices'][0][k] == b['reply']['choices'][0][k] for k in ('text','finish_reason'))
            for a,b in zip(left,right,strict=True))
        report['cross_configuration_frozen_passed'] = True
        report['cache_choices'] = cache_choices(run,spec)
        config = json.loads((run/'server_config.json').read_text())['vllm_extra_args']
        assert config[config.index('--max-num-seqs')+1] == '12'
        assert config[config.index('--max-num-batched-tokens')+1] == '2048'
        assert config[config.index('--max-num-scheduled-tokens')+1] == '1024'
        control = json.loads((run/'cuda_trace/control.json').read_text())
        assert control['profiler'] == dict(profiler='cuda',delay_iterations=256,max_iterations=32,ignore_frontend=True)
        assert [r['action'] for r in control['events']] == ['start_profile','stop_profile']
        witness = json.loads((run/'cuda_trace/observer_witness.json').read_text())['results']
        assert {r['rank'] for r in witness} == set(range(6)) and all(
            r['target_logits_delegates'] and r['assistant_logits_delegates'] and r['propose_delegates']
            and not r['tensor_outputs_copied_or_modified'] for r in witness)
        report['profile_witness'] = witness
        database, = (run/'cuda_trace').glob('decode*.sqlite')
        native_report, = (run/'cuda_trace').glob('decode*.nsys-rep')
        with sqlite3.connect(database.resolve().as_uri()+'?mode=ro',uri=True) as c:
            assert c.execute('PRAGMA integrity_check').fetchone()[0] == 'ok'
            strings = dict(c.execute('SELECT id,value FROM StringIds'))
            labels = Counter(text or strings.get(si,'') for text,si in c.execute('SELECT text,textId FROM NVTX_EVENTS'))
            kernels = dict(c.execute('SELECT deviceId,count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId'))
        assert set(kernels) == set(range(6)) and all(v > 0 for v in kernels.values())
        report['trace_kernel_counts'] = kernels
        report['NVTX_labels'] = {k:v for k,v in labels.items() if k.startswith(('execute_context','gemma31b_'))}
        report['head_and_proposal_marker_counts'] = {k:labels[k] for k in (
            'gemma31b_target_logits_M5_K5376','gemma31b_assistant_logits_M1_K1024','gemma31b_assistant_propose')}
        report['head_marker_attribution_available'] = all(v >= 16 for v in report['head_and_proposal_marker_counts'].values())
        report['trace_files'] = [dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in (database,native_report)]
        report['diagnostic_profile_capture_qualified'] = bool(report['public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['frozen_histories']['qualified'] and receipt['exit_code'] == 0 and not receipt['timed_out'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
        report['audit_traceback'] = traceback.format_exc()
    dependencies = [Path(__file__).resolve(), HERE/'MTP4_decode_profile_canary_audit.py',
        HERE/'MTP4_cached_isolated_history_work_audit.py', HERE/'audit_MTP4_lanes12.py',
        PERF/'inference_31b_mtp4_profile_worker.py', PERF/'inference_adk_31b_mtp4_decode_profile.py']
    report['auditor_sources_sha256'] = {str(p):sha(p) for p in dependencies}
    for p in dependencies:
        target = HERE/'audit_sources'/(sha(p)+'.py')
        if target.exists(): assert target.read_bytes() == p.read_bytes()
        else: target.write_bytes(p.read_bytes())
    save(HERE/'MTP4_decode_profile_closed_audit_v1.json',report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'MTP4_decode_profile_v1/queue')
    if run is not None: retain(run,HERE.parent/'MTP4_decode_profile_v1/run')
    print(json.dumps(dict(closed=True,qualified=report['diagnostic_profile_capture_qualified'],failure=report.get('audit_failure'),run=str(run))))


if __name__ == '__main__':
    audit()
