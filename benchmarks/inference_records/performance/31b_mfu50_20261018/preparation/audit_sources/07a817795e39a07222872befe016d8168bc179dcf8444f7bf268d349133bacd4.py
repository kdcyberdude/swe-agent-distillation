"""Close the MTP4 CUDA capture without crediting profiled timing as a speedup."""
from collections import Counter
import json
from pathlib import Path
import runpy
import sqlite3
import traceback

from prepare_partition import ROOT, HERE, PERF, sha, save
from value_columns_profile_canary_audit import audit_phase
from MTP4_pairs_CPU_frozen_audit import analyze_native as frozen_audit
from audit_MTP4_pairs_CPU_v2 import cache_choices
from MTP4_pairs_CPU_protocol_audit_v2 import audit_protocol
from MTP4_decode_pairs_native_audit import analyze_native as native_audit
from audit_long_context_v2 import frozen

LABEL = 'adk-31b-value-columns-profile-20261019-v1'


def audit():
    job = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt = json.loads((job/'receipt.json').read_text())
    manifest = json.loads((job/'job.json').read_text())
    path = HERE/'value_columns_profile_spec_v1.json'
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
        report['transport_protocol']=audit_protocol(run)
        diagnostic=native_audit(job,run,spec)
        report['native_protocol_and_resources_qualified']=diagnostic.pop('qualified')
        diagnostic['performance_qualified']=False
        report['profiled_native_diagnostic']=diagnostic
        report['native_actor_executed']=True
        summary=json.loads((run/'summary.json').read_text())
        assert summary['profiled_timing_is_diagnostic']
        expected=json.loads(json.loads((HERE/'value_columns_backend_installed_CPU_v3.json').read_text())['stdout'].splitlines()[-1])['witness']['candidate_kernel_source_sha256']
        columns=json.loads((run/'value_columns_after.json').read_text())['results']
        assert len(columns)==6 and {r['rank'] for r in columns}==set(range(6))
        assert all(r['installed'] and r['native_delegate'] and r['value_parts']==4 and r['fixed_for_entire_engine']
            and r['candidate_kernel_source_sha256']==expected and any(shape[2]==2 for shape in r['selected_shapes']) for r in columns)
        report['column_witness']=columns

        config = json.loads((run/'server_config.json').read_text())['vllm_extra_args']
        assert config[config.index('--max-num-seqs')+1] == '12'
        assert config[config.index('--max-num-batched-tokens')+1] == '2048'
        assert config[config.index('--max-num-scheduled-tokens')+1] == '1024'
        control = json.loads((run/'cuda_trace/control.json').read_text())
        assert control['profiler'] == dict(profiler='cuda',delay_iterations=256,max_iterations=32,ignore_frontend=True)
        assert [r['action'] for r in control['events']] == ['start_profile','stop_profile']
        assert control['workload']=='native12_actors_CPU_feedback'
        begin,end=diagnostic['summary']['measured_start_monotonic'],diagnostic['summary']['measured_end_monotonic']
        assert control['events'][0]['after_ns']/1e9<=begin<end<=control['events'][1]['before_ns']/1e9
        report['native_capture_control']=control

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
            identities=c.execute('SELECT id,uuid FROM TARGET_INFO_GPU').fetchall()
            assert {gpu for gpu,_ in identities}==set(range(6))
            assert all(uuid.removeprefix('GPU-')==spec['serving_gpu_uuids'][gpu].removeprefix('GPU-') for gpu,uuid in identities)
            rows=c.execute('SELECT deviceId,shortName,count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL GROUP BY deviceId,shortName').fetchall()
            selected={gpu:sum(n for device,name,n in rows if device==gpu and 'kernel_value_columns_4' in strings.get(name,'')) for gpu in range(6)}
            report['actual_profiled_column_kernel_counts']=selected

        assert set(kernels) == set(range(6)) and all(v > 0 for v in kernels.values())
        report['trace_kernel_counts'] = kernels
        report['NVTX_labels'] = {k:v for k,v in labels.items() if k.startswith(('execute_context','gemma31b_'))}
        report['head_and_proposal_marker_counts'] = {k:labels[k] for k in (
            'gemma31b_target_logits_M10_K5376','gemma31b_assistant_logits_M2_K1024','gemma31b_assistant_propose')}
        report['head_marker_attribution_available'] = (labels['gemma31b_target_logits_M10_K5376'] >= 8
            and labels['gemma31b_assistant_propose'] >= 8)
        last=next(r for r in witness if r['rank']==5)
        assert any(r['kind']=='assistant' and r['shape']==[2,1024] for r in last['shapes'])
        report['assistant_head_marker_scope'] = dict(recorded_CPU_NVTX_markers=labels['gemma31b_assistant_logits_M2_K1024'],
            native_warmed_head_shape=[2,1024],separate_head_timing_qualified=False,
            scope='Python head wrapper runs during graph capture; replay executes captured GPU nodes. Assistant GPU work is attributed inside the containing proposal range. No standalone head duration is inferred from absent markers.')
        report['prior_marker_only_rejection']=str(HERE/'value_columns_profile_closed_audit_v1.json')
        report['audit_correction']='Require replay-visible targetM10/proposal markers and actual column kernels on all6 GPUs. Retain absent assistant-head markers explicitly. Source/image/runtime/quality/cache/KV/protocol/hardware requirements unchanged; no GPU rerun.'
        report['trace_files'] = [dict(path=str(p),bytes=p.stat().st_size,sha256=sha(p)) for p in (database,native_report)]
        report['diagnostic_profile_capture_qualified'] = bool(report['public_canary']['initialization_and_native_MTP_proof_qualified']
            and report['frozen_histories']['qualified'] and report['native_protocol_and_resources_qualified']
            and report['head_marker_attribution_available'] and all(selected.values())
            and receipt['exit_code'] == 0 and not receipt['timed_out'])
    except Exception as error:
        report['audit_failure'] = type(error).__name__+': '+str(error)
        report['audit_traceback'] = traceback.format_exc()
    dependencies = [Path(__file__).resolve(), HERE/'value_columns_profile_canary_audit.py',
        HERE/'MTP4_pairs_CPU_frozen_audit.py', HERE/'audit_MTP4_pairs_CPU_v2.py',
        HERE/'MTP4_pairs_CPU_protocol_audit_v2.py',HERE/'MTP4_decode_pairs_native_audit.py',
        PERF/'inference_31b_value_columns_profile_worker.py', PERF/'inference_adk_31b_value_columns_profile.py']
    report['auditor_sources_sha256'] = {str(p):sha(p) for p in dependencies}
    for p in dependencies:
        target = HERE/'audit_sources'/(sha(p)+'.py')
        if target.exists(): assert target.read_bytes() == p.read_bytes()
        else: target.write_bytes(p.read_bytes())
    save(HERE/'value_columns_profile_closed_audit_v2.json',report)
    retain = runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'value_columns_profile_v1/queue')
    if run is not None: retain(run,HERE.parent/'value_columns_profile_v1/run')
    print(json.dumps(dict(closed=True,qualified=report['diagnostic_profile_capture_qualified'],failure=report.get('audit_failure'),run=str(run))))


if __name__ == '__main__':
    audit()
