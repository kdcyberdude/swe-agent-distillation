"""Closed-only CPU readout; candidates must contain both intended widths."""
import argparse,hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
LABEL='baseline32k-unsloth-E2B-func-residency-operation-v3'
J=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
R=ROOT/'benchmarks/results/training_perf'/LABEL/'reference.json'
OUT=H/'baseline32k-unsloth-E2B-func-residency-operation-v3-readout.json'
def read(p):
 raw=p.read_bytes();assert len(raw)<=32*2**20;return json.loads(raw),dict(path=str(p),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def run():
 assert os.sched_getaffinity(0)=={44} and not OUT.exists()
 queue,qp=read(J/'receipt.json');parent,pp=read(J/'worker/controller.json');r,rp=read(R);job,jp=read(J/'job.json');launch,lp=read(J/'launch.json');ap,ap_pin=read(H/(LABEL+'-admitted.json'))
 assert queue['label']==job['label']==LABEL and job['gpus']==queue['gpus']==[2] and job['kind']=='diagnostic'
 assert launch['job_sha256']==parent['queue_ingress']['job_sha256']==jp['sha256'] and launch['source_sha256']==job['source_sha256']
 assert launch['pid']==parent['queue_ingress']['actual_launch_pid'] and launch['uuids']==ap['GPU_UUIDs'] and parent['queue_ingress']['requested_lock_count']==2
 assert parent['root_admission_sha256']==ap_pin['sha256'] and parent['reference_receipt_sha256']==rp['sha256'] and r['closed']
 assert parent['actual_CPU_cores']==launch['cores']
 bytesread=0
 for name,digest in job['source_sha256'].items():
  p=Path(name);assert p.suffix not in ('.safetensors','.pt','.so');raw=p.read_bytes();assert hashlib.sha256(raw).hexdigest()==digest,name;bytesread+=len(raw)
 candidates=[x for x in r['cases'] if x['case']=='specialized_head_native_composition'];controls=[x for x in r['cases'] if x['case']=='eager_head_native_composition']
 valid_candidates=len(candidates)==2 and sorted(x['hidden_width'] for x in candidates)==[1536,5376]
 valid_controls=len(controls)==2 and sorted(x['hidden_width'] for x in controls)==[1536,5376]
 def numerical(rows):return all(x.get('returned') and x.get('backward_completed') and x.get('finite') and x.get('predeclared_limits_passed') and not x.get('error') for x in rows)
 candidate_pass=numerical(candidates) if valid_candidates and all('predeclared_limits_passed' in x for x in candidates) else None;control_pass=numerical(controls) if valid_controls and all('predeclared_limits_passed' in x for x in controls) else None
 negatives=r.get('negative_cases',[]);negative_pass=(all(x.get('expected_rejection') for x in negatives) if all(x.get('expected_rejection') is not None for x in negatives) else None) if len(negatives)==3 else None
 overall=bool(valid_candidates and valid_controls and candidate_pass and control_pass and negative_pass)
 first_error=next((x for x in r['cases'] if x.get('error')),None)
 snapshots=r.get('saved_hook_disabled_message_snapshots',[])
 compatible=bool(valid_candidates and all(x.get('returned') and x.get('backward_completed') and not x.get('error') for x in candidates) and negative_pass)
 if candidate_pass and control_pass and negative_pass is None:interpretation='All four positive compositions pass every predeclared forward/loss/gradient limit and complete backward. Both CPUfloat/D2H guards reject, but the cached final original-hook negative does not raise and remains unknown; overall gate is held.'
 elif overall:interpretation='All four composed operation cases returned and completed backward within the predeclared limits; all three negative guards rejected. This is reduced-operation qualification only.'
 elif compatible and candidate_pass and control_pass is False:interpretation='Both candidate compositions and negative guards pass; at least one native control exceeds a predeclared numerical limit. Overall failure is retained without changing tolerances.'
 else:interpretation='Candidate compatibility or numerical qualification remains failed or unknown. Inspect actual first causal error, error distributions and passive hook-state snapshots; do not infer wholemodel correctness or performance.'
 next_action='Root may review bounded model functional pilots only after actual candidate compatibility and numerical plus required negative evidence. Keep any native control failure distinct and retained.' if compatible and candidate_pass else ('Root must review the prior actual uncached API rejection alongside these four positive cases, or admit a separate isolated cold negative before lifting the held gate. No forced backend error or overall PASS.' if candidate_pass and control_pass and negative_pass is None else 'Prepare only a smallest causal operation-level repair from this closed evidence; no wholemodel retry, guard exemption or tolerance change.')
 status='NUMERIC_PASS_CACHED_NEGATIVE_UNKNOWN' if candidate_pass and control_pass and negative_pass is None else ('PASS_ALL_COMPOSED_CASES' if overall else ('CANDIDATE_PASS_NATIVE_CONTROL_FAIL' if compatible and candidate_pass and control_pass is False else 'CLOSED_FAIL_OR_UNKNOWN'))
 head_routes=[dict(case=x['case'],hidden_width=x['hidden_width'],fallback_state=x.get('head_fallback_state'),fallback_registry=x.get('head_fallback_registry'),compiled_specialized_head_no_fallback=(not x['head_fallback_state'].get('eager') and not x['head_fallback_state'].get('pending_eager') and x['head_fallback_state'].get('compiler_off') is False) if x.get('head_fallback_state') else None) for x in candidates]
 report=dict(schema='baseline32k_unsloth_E2B_func_residency_operation_readout_v3',created_UTC=datetime.now(timezone.utc).isoformat(),status=status,evidence=dict(queue=qp,parent=pp,reference=rp,job=jp,launch=lp,admission=ap_pin),source_pins_verified=dict(count=len(job['source_sha256']),bytes=bytesread,all_matched=True),allocation=dict(GPUs=[2],UUIDs=launch['uuids'],CPU_ids=launch['cores'],kind='diagnostic'),durable_storage=parent.get('durable_storage'),cleanup=dict(owned_consumer_removed=parent.get('owned_consumer_removed'),OOMKilled=parent.get('container_state',{}).get('OOMKilled'),cleanup_error=parent.get('cleanup_error')),actual_outcome=dict(worker_passed=r['passed'],parent_passed=parent['passed'],queue_exit_code=queue['exit_code'],candidate_count=len(candidates),control_count=len(controls),required_candidate_widths=[1536,5376],candidate_cases_complete=valid_candidates,control_cases_complete=valid_controls,candidate_numeric_pass=candidate_pass,control_numeric_pass=control_pass,candidate_forward_returned_count=sum(bool(x.get('returned')) for x in candidates),candidate_backward_completed_count=sum(bool(x.get('backward_completed')) for x in candidates),candidate_compatibility_actual=all(x.get('returned') and x.get('backward_completed') and not x.get('error') for x in candidates) if valid_candidates else None,negative_cases_pass=negative_pass,overall_derived_pass=overall),cases=r['cases'],negative_cases=negatives,saved_hook_disabled_message_snapshots=snapshots,specialized_head_compilation_routes=head_routes,first_causal_error=first_error,outer_error=r.get('error'),traceback=r.get('traceback'),backend_failing_graph=r.get('failing_graph'),graph_coverage='No actual backend graph captured; graph/fallback internals unknown' if not r.get('graphs') else 'Retained worker graph fields',declared_tolerances=r['declared_tolerances'],OP2_eager_control_outlier_retained=r.get('OP2_control_evidence'),bounded_timing=dict(queue_seconds=queue.get('wall_seconds'),worker_seconds=r.get('seconds'),scope='Diagnostic wall only; no performance claim'),interpretation=interpretation,next_precise_action=next_action,qualification=dict(instrumentation_compatibility=(compatible if negative_pass is not None else None),composed_candidate_numerical=candidate_pass,native_control_numerical=control_pass,composed_numerical=(bool(candidate_pass and control_pass) if candidate_pass is not None and control_pass is not None else None),wholepipeline_residency=None,training_quality=None,MFU=None,bandwidth=None,energy=None,speedup=None),resources=dict(CPU=44,RAM_limit_MiB=2048,framework_GPU_Docker_AP_queue_Git_calls=0,model_tensor_payload_reads=0))
 OUT.write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(dict(path=str(OUT),sha256=hashlib.sha256(OUT.read_bytes()).hexdigest())))
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('--read',action='store_true')
 if parser.parse_args().read:run()
 else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
