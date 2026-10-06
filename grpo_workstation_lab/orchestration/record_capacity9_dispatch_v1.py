"""Record original attempt9 workers and the verified interruption of attempt8."""
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p

for prefix in ('observe_capacity', 'run_observe_capacity'):
    source = G / 'orchestration' / (prefix + '8_v1.py')
    target = G / 'orchestration' / (prefix + '9_v1.py')
    with target.open('x') as stream:
        stream.write(source.read_text().replace('BACKWARD8', 'BACKWARD9').replace(
            'backward_v8.py', 'backward_v9.py').replace('observe_capacity8', 'observe_capacity9'))
subprocess.run(['/usr/bin/python3', str(G / 'orchestration/observe_capacity9_v1.py')], check=True)
O = G / 'experiments/BF16CONTEXT32KBACKWARD9'
proof_path = O / 'parent_actual_six_workers_loading_v1.json'
proof = json.loads(proof_path.read_text())
plan_path = R / 'workstation_campaign/parallel_plan_v1.json'
plan = json.loads(plan_path.read_text())
current = {**plan['current_job'], 'utc': datetime.now(timezone.utc).isoformat(),
    'primary_job': O.name, 'original_owner': proof['original_owner'],
    'phase': 'actual_six_GPU_loading_resumed_allocator_trial',
    'proof_path': str(proof_path.relative_to(R)), 'proof_sha256': p.sha(proof_path),
    'review_admission_path': str((O / 'parent_custom_backward_review_admission_v1.json').relative_to(R)),
    'previous_capacity8': 'host interruption during loading; allocator and backward remain unmeasured',
    'goal_turn_classification': 'progress: exact interruption audit, cleanup and fresh verified six-GPU launch'}
p.create(R / 'workstation_campaign/current_parallel_dispatch_v10.json', {
    **current, 'previous_current_job': plan['current_job']})
plan['current_job'] = current
plan_path.write_text(json.dumps(plan, indent=2)+'\n')
message = f'''## Current execution — {current['utc']}

Capacity9 resumes the interrupted allocator-only trial on all six campaign GPUs, with original PID{proof['original_owner']['main_pid']}/Invocation {proof['original_owner']['invocation_id']}. All six actual CUDA workers are bound. Same factory6/attention5/norm5/BF16 rank32/32768 math, expandable_segments:True,33CPU/201GiB aggregate and zeroSwap. Existing unchanged source review is bound to this invocation. No completed backward or genuineK6 cycle is claimed.

Capacity8's last heartbeat was04:40:26UTC during loading; the associated boot and later repeated restarts are preserved in BF16CONTEXT32KBACKWARD8/parent_actual_boot_history_v1.txt. Its exact original launcher/support/workers are absent and GPUs/ports/leases reconciled. This interruption provides no allocator or hardware-capacity conclusion. Capacity7's real full32768 forward/finite-loss success and efficient-attention backward512MiBOOM remain the last actual model result. GenuineK6 capture/update/export/resume and numerical qualification remain open. Exhaustive repeats are deferred. GPU6 is unrelated and untouched. Earlier entries below are historical.

'''
for relative in ('grpo_workstation_lab/STATUS.md', 'grpo_workstation_lab/PLAN.md',
        'workstation_campaign/STATUS.md', 'workstation_campaign/SCHEDULE.md'):
    path = R / relative
    path.write_text(message + path.read_text())
print(json.dumps({'dispatch_recorded': True, 'worker_count': len(proof['workers']),
    'original_pid': proof['original_owner']['main_pid']}))
