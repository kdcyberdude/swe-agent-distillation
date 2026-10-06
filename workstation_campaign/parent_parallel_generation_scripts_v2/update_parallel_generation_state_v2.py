from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
now = datetime.now(timezone.utc).isoformat()
def load(relative):
    return json.loads((ROOT / relative).read_text())
def sha(relative):
    return hashlib.sha256((ROOT / relative).read_bytes()).hexdigest()
def write(relative, data):
    path = ROOT / relative
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(data, indent=2) + '\n')
    temporary.replace(path)

proof_path = 'workstation_campaign/current_parallel_gpu_use_v4.json'
proof = load(proof_path)
assert proof['mean_observed_utilization_percent'] == {str(i):100.0 for i in range(6)}
plan_path = 'workstation_campaign/parallel_plan_v1.json'
plan = load(plan_path)
plan['updated_utc'] = now
plan['gpu_groups'][0]['current_state'] = 'original_seeded_5090_attempt_generating'
plan['gpu_groups'][0]['ready_work'] = '240 reviewed seeded attempts on12 saved baseline failures; automatic dispatch after exact terminal cleanup.'
plan['gpu_groups'][1]['current_state'] = 'original_4090_task7_generating_secondary3_waiting_for_terminal'
plan['gpu_groups'][1]['ready_work'] = '14 remaining individually approved tasks: canonical8..19,21/22. SecondaryV3 is active; its lifetime repair is being prepared on CPU.'
plan['latest_actual_parallel_observation'] = proof_path
plan['latest_actual_parallel_observation_sha256'] = sha(proof_path)
plan['automatic_queue_proofs']['actual_six_GPU_generation'] = dict(path='workstation_campaign/current_actual_six_gpu_generation_v3.json', sha256=sha('workstation_campaign/current_actual_six_gpu_generation_v3.json'))
plan['controller_expiry_policy'] = 'Repeat5090 controller covers all240 bounded attempts. SecondaryV3 has a7200-second cap; prepare its replacement before expiry, preserving original task7 and every unattempted task.'
plan['six_gpu_drain']['missing'] = ['Capacity2 has conditional independent approval. Concrete root launch, telemetry, source/model readiness and exact all-six predecessor cleanup remain required. Numerical replay4 still fails the optimizer gate.']
plan['six_gpu_drain']['pending_reviewed_job'] = 'BF16CONTEXT32KBACKWARD2'
plan['six_gpu_drain']['pending_review_path'] = 'grpo_workstation_lab/reports/qat_bf16_context32k_backward_v2_independent_prelaunch_review_v1.json'
plan['six_gpu_drain']['pending_review_sha256'] = sha(plan['six_gpu_drain']['pending_review_path'])
write(plan_path, plan)

registry_path = 'workstation_campaign/registry.json'
registry = load(registry_path)
registry['updated_utc'] = now
registry['parallel_schedule_sha256'] = sha(plan_path)
registry['active_campaign_gpu_jobs_at_last_reconciliation'] = [row['job'] for row in proof['attempts']]
registry['active_automatic_controller_ids'] = ['REPEAT5090QUEUEV1', 'SECONDARYCOHORTQUEUEV3']
registry['current_automatic_queue_proofs'] = plan['automatic_queue_proofs']
registry['latest_actual_gpu_generation_proof'] = proof_path
registry['current_autoqueue_package'] = dict(path='openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/candidate_package.json', sha256=sha('openscience_workstation_lab/experiments/REPEAT5090QUEUEV1_CPU1/candidate_package.json'), status='reviewed_original_controller_and_first_attempt_active')
registry['current_secondary_autoqueue'] = dict(path='openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV3_CPU1/candidate_package.json', sha256=sha('openscience_workstation_lab/experiments/SECONDARYCOHORTQUEUEV3_CPU1/candidate_package.json'), status='reviewed_original_controller_waiting_for_original_task7')
registry['current_exclusive_replay']['status'] = 'terminal_failed_numerical_gate_original_resources_reconciled'
for track in registry['tracks']:
    track['gpu_job_status'] = 'All six campaign GPUs generating in parallel; seven live samples averaged100% on each. Actual32k backward, optimizer and K6 remain unqualified.'
    if track['id'] == 'G1_GRPO_REPRODUCTION':
        track['next_gate'] = 'Prepare exact root admission for conditionally reviewed synthetic32k backward capacity2; repair numerical replay4 before optimizer/K6.'
    elif track['id'] == 'G2_CAMPAIGN_COMPLETION_POLICY':
        track['next_gate'] = 'Prevent secondary-controller expiry; keep both GPU queues independent and advance only after original actor/verifier cleanup.'
    else:
        track['next_gate'] = 'Continue the prospective32k seeded failure arm; preserve historical262k and32k first-attempt results separately.'
write(registry_path, registry)

section = f'''## Current state — {now}

All six campaign GPUs are generating in parallel. Seven equally spaced samples over about30 seconds, ending at{proof['utc']}, showed100% utilization on each of the three RTX5090s and three RTX4090s. Original main owners and all six GPU workers were verified. The measurement is a short observed window. See `workstation_campaign/current_parallel_gpu_use_v4.json`; the earlier call-spanning observation is `current_actual_six_gpu_generation_v3.json`.

The5090 queue now runs240 prospective seeded attempts:20 on each of12 saved baseline failures. Its first attempt is canonical#2 `rich_3676`, seed2026093000. The4090 queue continues original canonical#7 `fastapi_13786`. Both queues dispatch successors after original task, verifier and actor cleanup. The previous5090 idle interval followed native-queue exhaustion; that queue and original QATSERVICEV91 were cleaned before the new queue launched. SecondaryV3's7200-second controller lifetime can expire during a long task; a replacement covering the remaining bounded tasks is being prepared on CPU.

Both groups enforce32,768 tokens for input, reasoning and output combined. The audit found no combined-budget violations in completed calls or exact-tokenized request budgets. Actual5090 server logs confirm channelFP8 with CutlassFP8ScaledMMLinearKernel. Requests forward temperature1, top_p0.95 and the declared seed; the pinned model default is top_k20. These observations establish execution and resource use; no repeat verifier outcome is claimed yet.

Parent units cap18 CPU threads and196GiB. Including both external Docker actors gives22 CPU threads and212GiB, within48 threads and214.95GiB campaign RAM headroom. Each actor has an8GiB RAM cap and a16GiB RAM-plus-swap cap; actual swap was zero in this audit. GPU6 remains outside the campaign.

Capacity2 has conditional independent approval for one synthetic32k BF16 forward/backward with no optimizer. Concrete root launch, telemetry, source/model admission and exact all-six predecessor cleanup remain required. Numerical replay4 still fails the optimizer gate. Actual32k backward, genuineK6, update/export/sync/resume, pilot and full reproduction remain open.

Earlier entries below are historical.

'''
for relative in ('workstation_campaign/STATUS.md', 'workstation_campaign/SCHEDULE.md', 'grpo_workstation_lab/STATUS.md', 'grpo_workstation_lab/PLAN.md', 'openscience_workstation_lab/STATUS.md'):
    path = ROOT / relative
    path.write_text(section + path.read_text())

archive = ROOT / 'workstation_campaign/parent_parallel_generation_scripts_v2'
archive.mkdir(mode=0o700)
hashes = {}
for name in ('capture_six_gpu_generation_v3.py', 'run_capture_six_gpu_generation_v3.py', 'audit_parallel_gpu_use_v4.py', 'run_audit_parallel_gpu_use_v4.py', 'update_parallel_generation_state_v2.py'):
    source = Path('/tmp') / name
    target = archive / name
    target.write_bytes(source.read_bytes())
    target.chmod(0o400)
    hashes[name] = hashlib.sha256(target.read_bytes()).hexdigest()
(archive/'source_sha256.json').write_text(json.dumps(hashes, indent=2)+'\n')
(archive/'source_sha256.json').chmod(0o400)
print(json.dumps(dict(updated_utc=now, actual_proof=proof_path, six_GPU_means=proof['mean_observed_utilization_percent'])))
