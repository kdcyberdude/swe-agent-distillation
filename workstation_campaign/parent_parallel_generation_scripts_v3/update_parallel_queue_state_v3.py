from datetime import datetime,timezone
import hashlib,json
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');now=datetime.now(timezone.utc).isoformat()
load=lambda rel:json.loads((R/rel).read_text())
sha=lambda rel:hashlib.sha256((R/rel).read_bytes()).hexdigest()
def write(rel,data):
 path=R/rel;temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
proof='workstation_campaign/current_actual_six_gpu_generation_v8.json';actual=load(proof)
repeat='openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1'
secondary='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV5_CPU1'
owner=load('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV5/parent_queue_owned_v1.json')
completed=[]
for slot in range(1,4):
 row=load(f'{repeat}/slot_{slot:03d}/attempt.json')['row'];terminal=load(f'{repeat}/slot_{slot:03d}/terminal.json')
 assert terminal['task_result']['verification']['resolved'] is True
 completed.append(dict(slot=slot,seed=row['seed'],canonical_task_number=row['canonical_task_number'],instance_id=row['instance_id'],verifier_resolved=True,terminal_receipt_sha256=sha(f'{repeat}/slot_{slot:03d}/terminal.json')))
plan_path='workstation_campaign/parallel_plan_v1.json';plan=load(plan_path);plan['updated_utc']=now
plan['gpu_groups'][0].update(current_job='AGENTICFP8REPEAT32K5090V1F01A04',current_caller='AGENTICFP8REPEAT32K5090V1F01A04',current_state='original_fourth_seeded_attempt_generating',prepared_next_job='AGENTICFP8REPEAT32K5090V1F01A05',request_queue=['32768 combined tokens; output request up to16384, reduced using exact prompt tokens and reservation.'],completed_seeded_attempts=completed)
plan['gpu_groups'][1].update(current_job='AGENTICFP8COMP32KV108',current_caller='AGENTICFP8COMP32KV108',canonical_task_number=8,instance_id='requests_7505',current_state='original_task8_generating_secondary5_automatically_waiting',prepared_next_job='AGENTICFP8COMP32KV109',ready_work='Reviewed SecondaryV5 continues13 untouched canonical9..19,21/22 after exact original8 terminal cleanup. Controller bound211350 seconds covers the remaining task bounds.')
plan['latest_actual_parallel_observation']=proof;plan['latest_actual_parallel_observation_sha256']=sha(proof)
plan['automatic_queue_proofs']['actual_six_GPU_generation']=dict(path=proof,sha256=sha(proof))
plan['automatic_queue_proofs']['seeded5090_actual_handoff']=dict(path=f'{repeat}/parent_actual_handoff_001_to_002_v1.json',sha256=sha(f'{repeat}/parent_actual_handoff_001_to_002_v1.json'))
plan['automatic_queue_proofs']['secondary_queue']=dict(path=f'{secondary}/parent_authorization_v1.json',sha256=sha(f'{secondary}/parent_authorization_v1.json'),original_controller_owner_path='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV5/parent_queue_owned_v1.json')
plan['controller_expiry_policy']='Both controller lifetimes now cover their frozen bounded task queues: repeat5090=3621690 seconds; secondary5=211350 seconds. Finish current tasks/verifiers and yield when an exact reviewed six-GPU primary job is concretely ready.'
plan['shared_limits']['support_cpu_threads']=2;plan['shared_limits']['support_ram_caps_gib']=4
plan['shared_limits']['aggregate_parent_plus_actor_CPU_cap']=22;plan['shared_limits']['aggregate_parent_plus_actor_RAM_cap_GiB']=212
plan['shared_limits']['planned_automatic_queue_CPU']=22;plan['shared_limits']['planned_automatic_queue_GiB']=212
plan['prepared_secondary_queue_packet']=f'{secondary}/candidate_package.json'
plan['six_gpu_drain']['current_ready']=False
plan['six_gpu_drain']['missing']=['Capacity2 conditional approval and actual full model hash are ready; concrete root launch/telemetry and original all-six predecessor drain remain required. Numerical replay4 still fails for optimizer/K6.']
write(plan_path,plan)
regpath='workstation_campaign/registry.json';reg=load(regpath);reg['updated_utc']=now;reg['parallel_schedule_sha256']=sha(plan_path)
reg['active_campaign_gpu_jobs_at_last_reconciliation']=[group['current_job'] for group in plan['gpu_groups']]
reg['active_automatic_controller_ids']=['REPEAT5090QUEUEV1','SECONDARYCOHORTQUEUEV5'];reg['current_automatic_queue_proofs']=plan['automatic_queue_proofs'];reg['latest_actual_gpu_generation_proof']=proof
reg['current_secondary_autoqueue']=dict(path=f'{secondary}/candidate_package.json',sha256=sha(f'{secondary}/candidate_package.json'),status='reviewed_fresh_admitted_original_controller_live',original_owner=owner)
for track in reg['tracks']:
 track['gpu_job_status']='All six campaign GPUs generating concurrently at latest original-owner/call-spanning sample,100% each; first3 seeded5090 attempts verifiedTrue and fourth dispatched automatically. Actual32k backward/optimizer/K6 remain unqualified.'
 if track['id']=='G2_CAMPAIGN_COMPLETION_POLICY':track['next_gate']='Maintain both independent automatic queues; both controller lifetimes cover their bounded queues. Drain only for a concretely ready reviewed all-six job.'
write(regpath,reg)
snapshot=dict(utc=now,actual_generation_proof=proof,actual_generation_proof_sha256=sha(proof),secondary_original_controller=owner,repeat_completed_first3=completed,combined_token_limit=32768,aggregate_parent_plus_actor_caps=dict(cpu_threads=22,RAM_GiB=212,Docker_slots=2),no_matched_causal_quality_or_training_claim=True)
with (R/'workstation_campaign/current_parallel_dispatch_v3.json').open('x') as file:json.dump(snapshot,file,indent=2);file.write('\n')

text=f'''## Current state — {now}

The three RTX 5090s and three campaign RTX 4090s are generating concurrently. The observation at {actual['utc']} records 100% utilization on each, binds both live model calls and all six original GPU workers, and follows the controller replacement. See `workstation_campaign/current_actual_six_gpu_generation_v8.json`. A prior 30-second window sampled all six at 100% throughout. Short model-loading and tool/verifier gaps remain part of whole-task cost.

The 5090 queue completed its first three seeded attempts on canonical #2 `rich_3676`, each with an external verifier pass, and automatically started the fourth. The measured first handoff took 3.075 seconds from terminal completion to dispatch, followed by 71.335 seconds to the successor's first model call. The 4090 queue completed original #7 and advanced to #8 `requests_7505`.

Both queues now have controller lifetimes covering their remaining bounded work. Reviewed SecondaryV5 is live as PID {owner['main_pid']}, Invocation {owner['invocation_id']}, and waits for exact original #8 cleanup before canonical #9. It preserves all 13 remaining individual approvals. The original short-lived controller was stopped with #8 still running; no GPU model or actor was signaled. V4's stale handoff proposal is preserved and was never launched. Repeat5090 continues the prospective 240-slot failure arm. Neither queue needs manual task dispatch.

The combined input, reasoning and output ceiling is 32,768 tokens. Two model jobs, two controllers and both Docker actor caps total 22 CPU threads and 212 GiB, within campaign headroom. GPU6 remains outside the campaign. Three repeat passes do not establish pass@20 or a matched causal quality improvement.

Capacity2 has conditional independent approval and a newly verified full checkpoint hash. Concrete root launch/telemetry, fresh admission and exact all-six predecessor cleanup remain required; the queues continue meanwhile. Numerical replay4 still fails the optimizer gate. Actual 32k backward, genuine K6, update/export/sync/resume, pilot and full reproduction remain open.

Earlier entries below are historical.

'''
for rel in ('workstation_campaign/STATUS.md','workstation_campaign/SCHEDULE.md','grpo_workstation_lab/STATUS.md','grpo_workstation_lab/PLAN.md','openscience_workstation_lab/STATUS.md'):
 path=R/rel;path.write_text(text+path.read_text())

archives={
 'openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV5_CPU1/parent_root_scripts_v1':['prepare_secondary_queue_v4.py','derive_secondary_queue_v5_v1.py','run_derive_secondary_queue_v5_v1.py','prepare_secondary_queue_v5.py','stop_original_secondary3_controller_v1.py','run_stop_original_secondary3_controller_v1.py','root_secondary5_admit_v1.py','run_root_secondary5_admit_v1.py'],
 'grpo_workstation_lab/experiments/BF16CONTEXT32KBACKWARD2/parent_model_hash_scripts_v1':['check_capacity2_model_v1.py','run_check_capacity2_model_v1.py'],
 'workstation_campaign/parent_parallel_generation_scripts_v3':['record_repeat5090_handoff_v1.py','run_record_repeat5090_handoff_v1.py','capture_six_gpu_generation_v5.py','capture_current_generation_v6.py','capture_six_gpu_generation_v6.py','capture_current_generation_v7.py','capture_six_gpu_generation_v7.py','capture_current_generation_v8.py','capture_six_gpu_generation_v8.py','run_capture_current_generation_v8.py','update_parallel_queue_state_v3.py'],
 'openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV4_CPU1/parent_root_scripts_v1':['prepare_secondary_queue_v4.py','run_prepare_secondary_queue_v4.py','root_secondary4_handoff_v1.py','run_root_secondary4_handoff_v1.py'],
}
for rel,names in archives.items():
 folder=R/rel;folder.mkdir(mode=0o700);hashes={}
 for name in names:
  target=folder/name;target.write_bytes((Path('/tmp')/name).read_bytes());target.chmod(0o400);hashes[name]=hashlib.sha256(target.read_bytes()).hexdigest()
 (folder/'source_sha256.json').write_text(json.dumps(hashes,indent=2)+'\n');(folder/'source_sha256.json').chmod(0o400)
print(json.dumps(dict(updated_utc=now,automatic_controllers=reg['active_automatic_controller_ids'],generation_proof=proof,completed_seeded_verifier_passes=3,combined_token_limit=32768)))
