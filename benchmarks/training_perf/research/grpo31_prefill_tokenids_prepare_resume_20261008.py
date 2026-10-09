"""Retain missing-control failure; create fresh default-off corrected packet."""
import copy
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import resource
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grpo31_prefill_tokenids_phase_resume_20261008 as phase
import grpo31_prefill_tokenids_readout_resume_20261008 as reader
d=phase.d


def spec(path):
    path=Path(path).resolve();return dict(path=str(path),sha256=d.sha(path))


def main():
    began=time.monotonic();os.sched_setaffinity(0,{46,47})
    resource.setrlimit(resource.RLIMIT_AS,(2*2**30,2*2**30))
    stem='grpo31-prefill-tokenids-resume-20261008'
    paths={name:HERE/(stem+'-'+suffix+'-v1.json') for name,suffix in (
        ('failure','failure-analysis'),('template','service-template'),('preparation','preparation'),
        ('manifest','manifest-preparation'),('readout','readout-preparation'),('freeze','source-freeze'))}
    d.require(all(not p.exists() for p in paths.values()),'Create-only retained analysis and preparations')
    created=datetime.now(timezone.utc).isoformat()
    root_observation=HERE/'grpo31-actor-gpu5-prefill-resume-20261008-root-failed-readout-observation-v1.json'
    d.require(d.sha(root_observation)=='0be70be307a162db690ff8d5f11d78a0f45045c7b46b752754f1b5b87d3324dc','Exact failed CPU observation required')
    job=d.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_actor_gpu5_prefill_phase_resume_20261008_v2'
    receipt=d.read(job/'receipt.json');result=d.read(job/'worker/result.json')
    artifact=Path(result['service_artifact_root']);body=d.read(artifact/'short/request.json')
    response=d.read(artifact/'short/response.json');transport=d.read(artifact/'short/transport.json')
    workers=[];terminals=[]
    for p in (artifact/'capture').glob('worker-*.json'):
        v=d.read(p)
        if v['native_request_id'].startswith(response['id']+'-'):workers.append((p,v))
    for p in (artifact/'capture').glob('terminal-*.json'):
        v=d.read(p)
        if v['request_id']==response['id']:terminals.append((p,v))
    workers.sort(key=lambda row:row[1]['position']);d.require(len(workers)==8 and len(terminals)==1,'Actual eight-row scalar tap metadata')
    rows=response['choices'][0]['logprobs']['content'];tokens=response['choices'][0]['token_ids']
    d.require(body==phase.prior.short_body() and 'return_tokens_as_token_ids' not in body,'Exact original missing-control request')
    d.require(receipt['exit_code']==0 and receipt['reason']=='completed' and receipt['wall_seconds']<=900
        and result['error'] is None and result['cleanup']['terminal']['main_pid']==0
        and result['cleanup']['private_TMP']['removed'] is True,'Actual completed/closed prefilling phase')
    metadata=dict(committed_steps=len(workers),positions=[v['position'] for _,v in workers],
        token_ids_match=[v['sampled_token_id'] for _,v in workers]==tokens==terminals[0][1]['generated_token_ids'],
        native_request_ID_matches=all(v['native_request_id']==terminals[0][1]['native_request_id'] for _,v in workers),
        HTTP_raw_score_matches=all(math.isclose(row['logprob'],v['raw_model_logprob'],rel_tol=0,abs_tol=1e-6)
            for row,(_,v) in zip(rows,workers)),
        sampling_controls_match=all(all(body[k]==value for k,value in v['requested'].items()) for _,v in workers),
        all_neutral_density_basis=all(v['density_basis']=='neutral_raw_equals_sampling' for _,v in workers),
        canonical_HTTP_token_labels=sum(row['token']=='token_id:'+str(token) for row,token in zip(rows,tokens)),
        example_decoded_HTTP_token=rows[0]['token'])
    files=[job/name for name in ('job.json','launch.json','receipt.json','worker/result.json')]
    files.extend(artifact/'short'/name for name in ('request.json','response.json','transport.json','request-body.raw.json','response-body.raw.json'))
    files.extend(p for p,_ in workers+terminals)
    files.extend([root_observation,HERE/'grpo31-actor-gpu5-prefill-resume-20261008-readout-admitted-plan-v2.json',
        HERE/'grpo31-actor-gpu5-prefill-resume-20261008-readout-result-v1-raw-http-view.json',
        d.ADAPTERS/'live_sampler_binding_v1.py',
        d.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/protocol.py',
        d.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/entrypoints/openai/chat_completion/serving.py'])
    failure=dict(schema='grpo31_full_prefill_missing_HTTP_control_failure_analysis_v1',created_utc=created,
        status='FAILED_ORIGINAL_NATIVE_HEAD_TRANSPORT_GATE_RETAINED',
        original_CPU_failure=dict(observation=spec(root_observation),exception='ValueError: HTTP request controls missing',
            standalone_process_log_exists=False,completed_readout_result_exists=False,
            note='Root saved tool-observed exit1 and exception explicitly; no standalone log/report was produced.'),
        cause=dict(missing_request_field='return_tokens_as_token_ids',original_required_value=True,
            binder='live_sampler_binding_v1.bind_http_completion',request_control_gate='lines64..72',
            subsequent_token_label_gate='lines98..107',wrong_ACTOR_scope=False,numerical_gate_reached=False,
            source_trace='Original raw HTTP request -> original native_current_head_verify_v2/base tap join -> unchanged live_sampler_binding_v1. Installed serving.py uses this flag to format logprob.token strings; model/sampling is not changed.'),
        scalar_capture_metadata=metadata,phase_wall_seconds=receipt['wall_seconds'],
        worker_elapsed_seconds=result['elapsed_seconds'],controller_features=result['controller_interpreter'],
        original_full_prefill_observed=dict(input_tokens=32760,output_tokens=8,combined_tokens=32768,
            HTTP_seconds=result['result']['capacity']['elapsed_seconds'],
            min_peak_free_bound_bytes=result['result']['capacity']['min_peak_free_bound_bytes'],
            actual_NVML_memory_MiB=int(result['result']['capacity']['actual_GPU_mapping'][2]),
            allocator_evidence_is_diagnostic=True,balanced_decode_speed_qualified=False),
        exact_cleanup_completed=True,strict_native_head_qualified=False,native_head_error_distribution_assessed=False,
        all_density_thresholds_unchanged=dict(mean_abs=.02,max_abs=.10),old_response_modified=False,
        can_repair_old_raw_transport_using_CPU=False,full_cycle_admission=False,optimizer_admission=False,
        quality_admission=False,hardware_limit_proven=False,automatic_promotion=False,
        next_correction='Fresh namespace/source-sealed request with ONLY return_tokens_as_token_ids=True. Preserve original raw old bytes/failed readout; new service epoch must earn its own source/owner/capacity/HTTP/head/density proof. No postcapture normalization or tolerance refit.',
        evidence_sha256={str(p):d.sha(p) for p in files})
    d.write(paths['failure'],failure)
    template=phase.actor.build('actor','RESUMHEADPP1OCT08GPU5PF2',8055,False)
    d.write(paths['template'],template)
    prep=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-preparation-v1.json'))
    prep.update(schema='grpo31_prefill_tokenids_phase_preparation_v1',created_utc=created,
        worker=spec(phase.__file__),service_template=spec(paths['template']),
        CPU_proof=spec(HERE/(stem+'-cpu-proof-v1.json')),failed_HTTP_control_retained=spec(paths['failure']),
        request_control_correction=dict(added_field='return_tokens_as_token_ids',value=True,
            model_sampler_math_unchanged=True,raw_old_response_modified=False),
        decision='Resolve missing original HTTP token-label control with one freshly owned32760P+8T/current-head neutral8token phase. Reuse unchanged serving/model/source recipe, preserve failed strict old transport. New current epoch must pass original0.02mean/0.10max native density; no automatic repeat, cap increase or fullcycle claim.',
        capacity_reuse_policy='Prior capacity/source math is reused as justification; original actual gate binds capacity to same new manifest/owner, so the new epoch repeats only its original15s request to establish current capacity, not a new balanced-decode benchmark.')
    prep['protocol'].insert(0,'Sole new request control return_tokens_as_token_ids=True must cause raw HTTP logprob.token strings token_id:<id>. Do not change raw output, score values, sampler controls or original native-head thresholds.')
    pins=dict(prep['source_sha256'])
    for p in (Path(phase.__file__),Path(reader.__file__),Path(__file__),HERE/'grpo31_prefill_tokenids_cpu_proof_resume_20261008.py',
        paths['template'],paths['failure'],HERE/(stem+'-cpu-proof-v1.json'),root_observation):pins[str(p)]=d.sha(p)
    prep['source_sha256']=pins;d.write(paths['preparation'],prep)
    manifest=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-manifest-preparation-v1.json'))
    admitted=HERE/(stem+'-admitted-plan-v2.json')
    manifest.update(label='grpo31_prefill_tokenids_phase_resume_20261008_v2',
        command=['/usr/bin/python3',str(Path(phase.__file__)), '--run','--plan',str(admitted),'--output','{output}'],
        decision=prep['decision'],source_sha256={**pins,str(paths['preparation']):d.sha(paths['preparation'])})
    d.write(paths['manifest'],manifest)
    cpu=copy.deepcopy(d.read(HERE/'grpo31-actor-gpu5-prefill-resume-20261008-readout-preparation-v1.json'))
    cpu.update(created_utc=created,reader=spec(reader.__file__),CPU_proof=prep['CPU_proof'],
        GPU_preparation=spec(paths['preparation']),GPU_manifest_preparation=spec(paths['manifest']),
        GPU_admitted_plan=dict(path=str(admitted),sha256=None),
        GPU_manifest=dict(path=str(HERE/(stem+'-manifest-v2.json')),sha256=None),
        job=str(d.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/manifest['label']),
        failed_HTTP_control_retained=spec(paths['failure']),request_control_correction=prep['request_control_correction'])
    cpu['prospective_gates'].insert(0,'Actual raw request contains return_tokens_as_token_ids=True and strict original tap/HTTP token_id label control succeeds without rewriting receipt bytes. All original native-head/density gates and thresholds unchanged.')
    cpu['source_sha256']={**manifest['source_sha256'],str(paths['manifest']):d.sha(paths['manifest'])}
    d.write(paths['readout'],cpu)
    frozen=[p for p in paths.values() if p!=paths['freeze']]+[Path(phase.__file__),Path(reader.__file__),Path(__file__),
        HERE/'grpo31_prefill_tokenids_cpu_proof_resume_20261008.py',HERE/(stem+'-cpu-proof-v1.json')]
    d.require(not any(n in sys.modules for n in ('torch','numpy','transformers','vllm','triton')),'No framework import')
    record=dict(schema='grpo31_prefill_tokenids_source_preparation_freeze_v1',status='DEFAULT_OFF_CORRECTED_REQUEST_READY',
        created_utc=created,source_sha256={str(p):d.sha(p) for p in frozen},GPU_source_pin_count=len(manifest['source_sha256']),
        GPU_calls=0,service_launches=0,framework_imports=0,model_payload_reads=0,
        actual_prior_scalar_metadata_read=True,actual_future_outcome_reads=0,
        CPU_affinity=sorted(os.sched_getaffinity(0)),wall_seconds=time.monotonic()-began,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    d.write(paths['freeze'],record)
    print(json.dumps(dict(status=record['status'],wall_seconds=record['wall_seconds'],pins=record['GPU_source_pin_count'],
        artifacts={k:spec(p) for k,p in paths.items()})))


if __name__=='__main__':main()
