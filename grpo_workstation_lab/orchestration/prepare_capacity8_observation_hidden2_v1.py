"""Bind attempt8 workers and prepare the next numerical discriminator on CPU."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p


def main():
    for prefix in ('observe_capacity', 'run_observe_capacity'):
        before = G / 'orchestration' / (prefix + '7_v1.py')
        after = G / 'orchestration' / (prefix + '8_v1.py')
        with after.open('x') as stream:
            stream.write(before.read_text().replace('BACKWARD7', 'BACKWARD8').replace(
                'backward_v7.py', 'backward_v8.py').replace('observe_capacity7', 'observe_capacity8'))
    subprocess.run(['/usr/bin/python3', str(G / 'orchestration/observe_capacity8_v1.py')], check=True)
    O = G / 'experiments/BF16CONTEXT32KBACKWARD8'
    proof_path = O / 'parent_actual_six_workers_loading_v1.json'
    proof = json.loads(proof_path.read_text())
    plan_path = R / 'workstation_campaign/parallel_plan_v1.json'
    plan = json.loads(plan_path.read_text())
    current = {**plan['current_job'], 'utc': datetime.now(timezone.utc).isoformat(),
        'primary_job': O.name, 'original_owner': proof['original_owner'],
        'phase': 'actual_six_GPU_loading_allocator_only_trial',
        'proof_path': str(proof_path.relative_to(R)), 'proof_sha256': p.sha(proof_path),
        'review_admission_path': str((O / 'parent_custom_backward_review_admission_v1.json').relative_to(R)),
        'previous_capacity7': 'six full32768 forwards/finite losses; efficient-attention backward512MiBOOM; exact cleanup complete',
        'allocator_delta': 'expandable_segments:True', 'model_and_gradient_math_changed': False}
    p.create(R / 'workstation_campaign/current_parallel_dispatch_v9.json', {
        **current, 'previous_current_job': plan['current_job']})
    plan['current_job'] = current
    plan_path.write_text(json.dumps(plan, indent=2)+'\n')
    description = f'''## Current execution — {current['utc']}

Capacity8 is loading on all six campaign GPUs, original PID{proof['original_owner']['main_pid']}/Invocation {proof['original_owner']['invocation_id']}. The only experimental delta is expandable_segments:True. Factory6, custom attention5, norm5, BF16 rank32, full32768 context and scoring/loss remain unchanged. Root reused the existing scoped source review and bound it to this launch; no fresh routine Bugbot gate. Main/support remain32CPU200GiB +1CPU1GiB, zeroSwap.

Capacity7 completed all six full32768 forwards and finite losses, then the three4090 ranks failed in efficient-attention backward allocating512MiB. Its saved C++ trace identifies that operator and the allocator reports1.29GiB reserved unallocated. Exact original main/support/workers/GPU/port/lease cleanup is preserved in BF16CONTEXT32KBACKWARD7/parent_capacity_terminal_cleanup_v1.json. One allocator-only trial precedes any additional gradient-math change. Actual full backward, numerical qualification and genuineK6 update/export/resume remain open. Exhaustive repeats remain deferred; all six GPUs currently belong to the primary attempt. Earlier entries below are historical.

'''
    for relative in ('grpo_workstation_lab/STATUS.md', 'grpo_workstation_lab/PLAN.md',
            'workstation_campaign/STATUS.md', 'workstation_campaign/SCHEDULE.md'):
        path = R / relative
        path.write_text(description + path.read_text())
    entry1 = G / 'adapters/natural17_hidden_crossover_v1.py'
    entry2 = G / 'adapters/natural17_hidden_crossover_v2.py'
    with entry2.open('x') as stream:
        stream.write(entry1.read_text().replace('NATURAL17HIDDENCROSSOVER1', 'NATURAL17HIDDENCROSSOVER2').replace(
            'natural17hiddencrossover1.service', 'natural17hiddencrossover2.service').replace(
            'qat_bf16_recomputed_policy_v5', 'qat_bf16_recomputed_policy_v6'))
    output = G / 'experiments/NATURAL17HIDDENCROSSOVER_CPU3'
    output.mkdir()
    test1 = G / 'experiments/NATURAL17HIDDENCROSSOVER_CPU2/actual_CPU_controls_v2.py'
    test2 = output / 'actual_CPU_controls_v3.py'
    with test2.open('x') as stream:
        stream.write(test1.read_text().replace('natural17_hidden_crossover_v1', 'natural17_hidden_crossover_v2'))
    command = [str(R / 'benchmarks/.venv/bin/python'), str(test2)]
    result = subprocess.run(command, capture_output=True, text=True, timeout=60,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    (output / 'actual_CPU_controls_v3.stdout').write_text(result.stdout)
    (output / 'actual_CPU_controls_v3.stderr').write_text(result.stderr)
    p.create(output / 'author_CPU_controls_v3.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'command': command, 'returncode': result.returncode,
        'source_sha256': {str(path.relative_to(R)): p.sha(path) for path in (entry1, entry2, test2)},
        'CUDA_VISIBLE_DEVICES': '', 'optimizer_steps': 0, 'GPU_launch_authorized': False,
        'scope': 'Same common-head discriminator, now bound to current factory6; no-gradient forward delegates unchanged attention4'})
    assert result.returncode == 0, result.stderr
    print(result.stdout)


if __name__ == '__main__':
    main()
