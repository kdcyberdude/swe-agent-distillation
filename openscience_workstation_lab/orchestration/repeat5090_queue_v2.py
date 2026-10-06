"""Automatically run frozen seeded5090 attempts; yield to reviewed sixGPU work."""

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'openscience_workstation_lab/experiments/REPEAT5090QUEUEV2_CPU1'
sys.path.insert(0, str(ROOT / 'grpo_workstation_lab/orchestration'))
sys.path.insert(0, str(ROOT / 'openscience_workstation_lab/orchestration'))
import lease_run_parallel_v1 as lease
import qatservicev90_eval_parent_support_v1 as parent
from secondary_cohort_queue_v7 import wait_terminal


def source_gate():
    package = json.loads((OUT / 'candidate_package.json').read_text())
    # Admitted manifests have three separately recorded approval fields.
    for relative, digest in package['source_sha256'].items():
        if parent.sha(ROOT / relative) != digest:
            raise RuntimeError(f'Repeat queue source changed: {relative}')
    auth = json.loads((OUT / 'parent_authorization_v1.json').read_text())
    report = ROOT / auth['review_path']
    decision = json.loads(report.read_text())
    if (parent.sha(report) != auth['review_sha256']
            or parent.sha(OUT / 'candidate_package.json') != auth['candidate_package_sha256']
            or decision.get('approval_marker') != 'APPROVED_REPEAT5090_QUEUE_V2'
            or decision.get('candidate_package_sha256') != auth['candidate_package_sha256']):
        raise RuntimeError('Exact independent repeat queue approval absent')
    original_report = ROOT / auth['original_review_path']
    original = json.loads(original_report.read_text())
    if (parent.sha(original_report) != auth['original_review_sha256']
            or original.get('approval_marker') != 'APPROVED_AGENTIC_FP8_REPEAT32K_5090_V1'
            or original.get('candidate_package_sha256') != auth['original_candidate_package_sha256']):
        raise RuntimeError('Original frozen 240-slot approval changed')
    return auth, original


def main():
    for row in json.loads((OUT / 'prospective_queue_v1.json').read_text())['remaining_tasks']:
        auth, decision = source_gate()
        if json.loads((ROOT / 'workstation_campaign/parallel_plan_v1.json').read_text())['six_gpu_drain']['current_ready']:
            parent.create(OUT / 'yielded_to_six_GPU_v1.json', {'next_slot': row['slot']})
            return
        path, candidate = ROOT / row['manifest_path'], ROOT / row['candidate_manifest_path']
        current, frozen = json.loads(path.read_text()), json.loads(candidate.read_text())
        mutable = {'status', 'admission', 'independent_review'}
        if ({k: v for k, v in current.items() if k not in mutable}
                != {k: v for k, v in frozen.items() if k not in mutable}
                or current.get('admission') != 'approved_after_independent_review'
                or current.get('independent_review') != auth['individual_review']
                or decision['candidate_manifest_sha256_by_slot'].get(str(row['slot'])) != parent.sha(candidate)):
            raise RuntimeError('Frozen repeat controls or approval changed')
        running = subprocess.run(['docker', 'ps', '-q', '--no-trunc'], capture_output=True,
                                 text=True, check=True, timeout=8).stdout.splitlines()
        if len(running) > 1:
            raise RuntimeError('Other Docker work exceeds its one slot')
        attempt = OUT / f"slot_{row['slot']:03d}"
        attempt.mkdir(mode=0o700)
        parent.create(attempt / 'attempt.json', {'utc': datetime.now(timezone.utc).isoformat(),
            'row': row, 'admitted_manifest_sha256': parent.sha(path)})
        command = ['/usr/bin/python3', str(ROOT / 'grpo_workstation_lab/orchestration/lease_run_parallel_v1.py'), str(path)]
        launched = subprocess.run(command, capture_output=True, text=True, timeout=45)
        parent.create(attempt / 'launch_return.json', {'command': command, 'returncode': launched.returncode,
            'stdout': launched.stdout, 'stderr': launched.stderr})
        if launched.returncode:
            raise RuntimeError('Repeat launch failed; no retry')
        artifact = Path(current['resource_request']['artifact_root'])
        inner, returned = json.loads((artifact / 'launch.json').read_text()), json.loads(launched.stdout)
        if (inner.get('returncode') != 0 or inner.get('argv') != lease.systemd_command(current)
                or inner.get('source_sha256', {}).get(str(path.relative_to(ROOT))) != parent.sha(path)
                or returned.get('id') != current['id']):
            raise RuntimeError('Repeat original launch return differs')
        unit = f"grpo-lab-{current['id'].lower()}.service"
        invocation = parent._returned_invocation(unit, inner['stderr'])
        owner = parent.identity(parent.Ops(), unit, [current['command']], invocation=invocation)
        if str(owner['main_pid']) != returned.get('main_pid_at_launch'):
            raise RuntimeError('Repeat original main PID changed')
        parent.create(attempt / 'original_owned.json', owner)
        parent.create(attempt / 'terminal.json', wait_terminal(current, owner))
    parent.create(OUT / 'queue_exhausted_v1.json', {'status': 'remaining_seeded_slots_attempted_once'})


if __name__ == '__main__':
    main()
