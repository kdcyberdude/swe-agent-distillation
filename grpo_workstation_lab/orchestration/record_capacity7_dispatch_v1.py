"""Record the freshly observed six-worker dispatch and current priority."""
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
O = G / 'experiments/BF16CONTEXT32KBACKWARD7'
proof_path = O / 'parent_actual_six_workers_loading_v1.json'
proof = json.loads(proof_path.read_text())
assert len(proof['workers']) == 6
owner = proof['original_owner']
p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
stamp = datetime.now(timezone.utc).isoformat()
plan_path = R / 'workstation_campaign/parallel_plan_v1.json'
plan = json.loads(plan_path.read_text())
current = {'utc': stamp, 'primary_job': 'BF16CONTEXT32KBACKWARD7',
    'phase': 'actual_six_GPU_model_loading', 'original_owner': owner,
    'worker_count': 6, 'combined_token_ceiling': 32768,
    'exhaustive_repeats_deferred': True, 'verified_K6_cycle_complete': False,
    'proof_path': str(proof_path.relative_to(R)), 'proof_sha256': p.sha(proof_path),
    'aggregate_CPU': 33, 'aggregate_RAM_GiB': 201,
    'previous_capacity6': 'interrupted by host reboot during loading; no backward result',
    'reused_focused_review_path': 'grpo_workstation_lab/reports/capacity5_backward_memory_focused_second_look_v1.json',
    'review_admission_path': str((O / 'parent_custom_backward_review_admission_v1.json').relative_to(R)),
    'independent_GPU_work': 'all six campaign GPUs occupied by primary; resume independent work when a group is free',
    'goal_turn_classification': 'progress: previous job launch/review; this turn reboot recovery, checkpoint verification and fresh six-GPU launch'}
p.create(R / 'workstation_campaign/current_parallel_dispatch_v8.json', {
    **current, 'previous_current_job': plan['current_job']})
plan['current_job'] = current
plan_path.write_text(json.dumps(plan, indent=2)+'\n')
text = f'''## Current execution — {stamp}

Capacity7 is loading across all three RTX5090 and three campaign RTX4090 GPUs. Original main PID{owner['main_pid']}, Invocation {owner['invocation_id']}; all six actual CUDA workers are bound in BF16CONTEXT32KBACKWARD7/parent_actual_six_workers_loading_v1.json. Main bounds are32CPU/200GiB/zeroSwap with separate1CPU/1GiB telemetry. Combined tokens remain32768 (16384prompt +16384action for this capacity check). No completed backward, real optimizer or genuineK6 cycle is claimed.

The workstation rebooted after Capacity6's last observation during model loading. Its original launcher/support are absent, campaign GPUs/ports clear, exact leases reconciled, and interruption evidence preserved in BF16CONTEXT32KBACKWARD6/parent_capacity_terminal_cleanup_v1.json. This yields no hardware capacity conclusion. The reboot changed the checkpoint device ID; a new complete23.3GB hash matches the original checkpoint. Capacity7 retains identical factory6/attention5 math, with new original-owner receipts and expensive C++ addr2line disabled. Existing scoped Bugbot review is reused and bound to this invocation; no routine fresh review waits on GPU execution. Primitive/actor numerical and optimizer qualification remain closed.

Actual32k backward and one verified genuineK6 update/export/resume remain first; exhaustive repeats are deferred. All six GPUs belong to the primary attempt. Independent GPU work resumes when a primary stage leaves a group unused. GPU6 remains unrelated and untouched. Earlier entries below are historical.

'''
for relative in ('grpo_workstation_lab/STATUS.md', 'grpo_workstation_lab/PLAN.md',
        'workstation_campaign/STATUS.md', 'workstation_campaign/SCHEDULE.md'):
    path = R / relative
    path.write_text(text + path.read_text())
print(json.dumps(current))
