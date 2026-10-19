"""Close first-sample capture and compare real operands on CPU without rerunning."""
import json
from pathlib import Path
import runpy
import subprocess
import traceback

from prepare_partition import ROOT,HERE,PERF,sha,save
from pipeline_capture_canary_audit import audit_phase
from audit_partition import collector_closure
from inference_adk_31b_mtp4_native import validate_runtime
from inference_adk_31b_natural_pipeline import frozen_match
from inference_adk_31b_mtp4_cache_control import seed_rows

LABEL='adk-31b-pipeline-capture-20261019-v1'


def audit():
    job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
    receipt=json.loads((job/'receipt.json').read_text());manifest=json.loads((job/'job.json').read_text())
    path=HERE/'pipeline_capture_spec_v1.json';assert sha(path)==manifest['source_sha256'][str(path)]
    for digest in manifest['source_sha256'].values():assert sha(job/'sources'/digest)==digest
    spec=json.loads(path.read_text()); location=job/'worker/campaign_location.json'
    attempts=sorted((Path(spec['prepared'])/'runs').glob('*'))
    run=Path(json.loads(location.read_text())['directory']) if location.exists() else attempts[0] if len(attempts)==1 else None
    report=dict(closed=True,receipt=receipt,run=str(run),first_sample_capture_protocol_closed=False,
        full_quality_qualified=False,native_task_quality_qualified=False,sustained_50pct_qualified=False,promoted=False)
    try:
        assert run is not None
        report['public_canary']=audit_phase(job,run,spec,receipt['exit_code'],receipt['timed_out'])
        assert report['public_canary']['initialization_and_native_MTP_proof_qualified']
        result=json.loads((run/'summary.json').read_text())
        assert result['completed'] and not result['ADK_actor_executed'] and not result['promoted']
        records=json.loads((run/'first_sample_capture_after.json').read_text())['results']
        captured=next(r for r in records if r['capture'])
        assert captured['counts']==dict(serial_before=6,isolated6=6) and captured['native_methods_restored']
        native=json.loads((HERE/'pipeline_capture_installed_CPU_v1.json').read_text())
        native_hash=json.loads(native['stdout'].strip().splitlines()[-1])['native_execute_source_sha256']
        before=json.loads((run/'first_sample_capture_before.json').read_text())['results']
        assert {r['rank'] for r in before}=={r['rank'] for r in records}==set(range(6))
        assert all(r['pipeline_stage']['native_execute_source_sha256']==native_hash for r in before)
        assert all(r['pipeline_stage']['counts']==dict(serial_before=6,isolated6=6) and r['pipeline_stage']['native_execute_restored'] for r in records)
        assert json.loads((run/'first_sample_capture/summary.json').read_text())['records']==captured['records']
        runtime=json.loads((run/'first_sample_capture_runtime.json').read_text())['results'];validate_runtime(runtime,after=True)
        phases={phase:json.loads((run/'first_sample_probe'/(phase+'.json')).read_text())['responses'] for phase in ('serial_before','isolated6')}
        assert all(len(rows)==6 and [r['session'] for r in rows]==list(range(6)) for rows in phases.values())
        reference=Path(spec['cache_pinned_frozen_reference']);assert sha(reference)==spec['cache_pinned_frozen_reference_sha256']
        frozen_match(json.loads(reference.read_text())['responses'],phases['serial_before'])
        try:frozen_match(phases['serial_before'],phases['isolated6']);gate=True
        except ValueError:gate=False
        assert result['original_frozen_gate_passed']==gate
        report['original_mixed_frozen_gate_passed']=gate
        steps=[json.loads(l) for l in (run/'mtp_history_steps.jsonl').read_text().splitlines()]
        steps=[s for s in steps if s['phase'] in phases and s['total_tokens']]
        assert steps and all(s['token_budget']==1024 and s['engine_capacity']==2048 and s['pipeline_batches']==7 and s['speculative']
            and 0<s['total_tokens']<=1024 and s['total_tokens']==sum(s['scheduled'].values()) for s in steps)
        assert all(len(s['scheduled'])==1 for s in steps if s['phase']=='serial_before')
        report['actual_mixed_batches']=sum(s['phase']=='isolated6' and len(s['scheduled'])>1 for s in steps)
        assert report['actual_mixed_batches']>0
        expected={r['relative']:r for r in seed_rows(spec)}
        choices=json.loads((run/'first_sample_capture_cache.json').read_text());assert len(choices)==len(expected)==130
        normalize=lambda v:{k:x for k,x in v.items() if k not in ('time_taken_ms','triton_cache_hash')}
        for row in choices:
            file=run/row['relative'];assert sha(file)==row['sha256'] and normalize(json.loads(file.read_text()))==normalize(expected[row['relative']]['value'])
        assert set(expected)=={r['relative'] for r in choices}
        report['cacheA130_retained']=True
        probe=HERE/'compare_pipeline_capture_CPU.py'
        command=['docker','run','--rm','--runtime=runc','--network=none','--read-only','--cpus=2','--memory=3g',
            '--tmpfs','/tmp:rw,size=192m','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void',
            '-e','OMP_NUM_THREADS=1','-e','OPENBLAS_NUM_THREADS=1','--mount','type=bind,src='+str(run)+',dst=/run,readonly',
            '--mount','type=bind,src='+str(probe)+',dst=/probe.py,readonly',
            '--mount','type=bind,src='+str(HERE/'compare_first_sample_capture_CPU.py')+',dst=/compare_first_sample_capture_CPU.py,readonly','--entrypoint','/usr/bin/python3',spec['image'],'-B','/probe.py']
        compared=subprocess.run(command,capture_output=True,text=True,timeout=100)
        report['CPU_comparison']=dict(returncode=compared.returncode,command=command,stdout=compared.stdout,stderr=compared.stderr,source_sha256=sha(probe))
        assert compared.returncode==0,compared.stderr[-2000:]
        report['first_sample_comparison']=json.loads(compared.stdout.strip().splitlines()[-1])
        assert report['first_sample_comparison']['completed'] and report['first_sample_comparison']['first_sample_pairs']==6
        assert report['first_sample_comparison']['all72stage_rows_mapped'] and report['first_sample_comparison']['all_last_stage_rows_equal_native_prehead_inputs']
        report['collector_closure']=collector_closure(run/'performance')
        report['first_sample_capture_protocol_closed']=receipt['exit_code']==0 and not receipt['timed_out']
        report['scope']='Original numerical failure stays failed. This closes capture/mapping/runtime/source/cache/hardware protocol only; no model quality or serving timing/MFU result.'
    except Exception as error:
        report['audit_failure']=type(error).__name__+': '+str(error);report['audit_traceback']=traceback.format_exc()
    report['auditor_source_sha256']=sha(Path(__file__).resolve())
    save(HERE/'pipeline_capture_closed_audit_v1.json',report)
    retain=runpy.run_path(str(ROOT/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/retain_inference_evidence.py'))['retain']
    retain(job,HERE.parent/'pipeline_capture_v1/queue')
    if run is not None:retain(run,HERE.parent/'pipeline_capture_v1/run')
    print(json.dumps(dict(closed=True,capture_protocol_closed=report['first_sample_capture_protocol_closed'],failure=report.get('audit_failure'),run=str(run))))


if __name__=='__main__':audit()
