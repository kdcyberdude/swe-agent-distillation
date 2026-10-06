"""Prepare the factory6 learner binding and check only the changed boundary."""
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
    entry7 = G / 'adapters/qat_recomputed_serial_update_v7.py'
    entry8 = G / 'adapters/qat_recomputed_serial_update_v8.py'
    source = entry7.read_text().replace('qat_recomputed_serial_update_v7', 'qat_recomputed_serial_update_v8').replace(
        'recomputed_serial_learner_admissions_v7', 'recomputed_serial_learner_admissions_v8').replace(
        'qat_bf16_recomputed_policy_v5', 'qat_bf16_recomputed_policy_v6').replace(
        'gemma_tiled_efficient_training_v4', 'gemma_tiled_efficient_training_v5')
    with entry8.open('x') as out:
        out.write(source)
    report7 = G / 'reports/qat_recomputed_serial_update_v7_cpu_candidate.json'
    report = json.loads(report7.read_text())
    for relative, digest in report['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    changed = (entry8, G / 'adapters/qat_bf16_recomputed_policy_v6.py',
        G / 'adapters/gemma_tiled_efficient_training_v5.py', G / 'tests/test_gemma_block_backward_v5.py')
    report['source_sha256'].update({str(path.relative_to(R)): p.sha(path) for path in changed})
    report['kind'] = 'qat_recomputed_serial_update_v8'
    report['status'] = 'root_focused_CPU_candidate_no_execution_admission'
    report['attention_backend'] = 'gemma_tiled_efficient_training_v5'
    report['full32k_backward_qualified'] = False
    report['actor_numerical_qualified'] = False
    report['optimizer_execution_authorized'] = False
    p.create(G / 'reports/qat_recomputed_serial_update_v8_cpu_candidate.json', report)
    out_dir = G / 'experiments/SERIALBF16GROUPEDCPU8'
    out_dir.mkdir()
    test = (G / 'experiments/SERIALBF16GROUPEDCPU7/actual_boundary_CPU_v1.py').read_text().replace(
        'qat_recomputed_serial_update_v7', 'qat_recomputed_serial_update_v8').replace(
        'qat_bf16_recomputed_policy_v5', 'qat_bf16_recomputed_policy_v6').replace(
        'gemma_tiled_efficient_training_v4', 'gemma_tiled_efficient_training_v5')
    test_path = out_dir / 'actual_boundary_CPU_v1.py'
    with test_path.open('x') as out:
        out.write(test)
    command = [str(R / 'benchmarks/.venv/bin/python'), str(test_path)]
    result = subprocess.run(command, env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''},
        capture_output=True, text=True, timeout=60)
    (out_dir / 'actual_boundary_CPU_v1.stdout').write_text(result.stdout)
    (out_dir / 'actual_boundary_CPU_v1.stderr').write_text(result.stderr)
    prior = G / 'experiments/SERIALBF16GROUPEDCPU7/parent_focused_CPU_verification_v1.json'
    reuse = json.loads(prior.read_text())['reused_unchanged_export_optimizer_RNG_resume_proof_sha256']
    p.create(out_dir / 'parent_focused_CPU_verification_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'command': command,
        'returncode': result.returncode, 'source_sha256': report['source_sha256'],
        'CUDA_VISIBLE_DEVICES': '', 'real_optimizer_steps': 0,
        'reused_unchanged_export_optimizer_RNG_resume_proof_sha256': reuse,
        'scope': 'Factory6/attention5/meta/32k binding only; actual numerical and genuine K6 gates required',
        'new_Bugbot_review_requested': False})
    assert result.returncode == 0, result.stderr
    print(result.stdout)


if __name__ == '__main__':
    main()
