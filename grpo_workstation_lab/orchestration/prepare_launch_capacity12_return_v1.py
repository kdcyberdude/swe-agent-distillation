"""One actual 32768 trial of the focused attention-gradient return fix."""
import ast
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
load = lambda path: json.loads(path.read_text())
PRIOR = G / 'experiments/BF16CONTEXT32KBACKWARD11'
OUT = G / 'experiments/BF16CONTEXT32KBACKWARD12'
SUPPORT = G / 'experiments/BF16CONTEXT32KBACKWARD12TELEMETRY1'

def main():
    cleanup = load(PRIOR / 'parent_capacity_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['original_workers_absent']
    assert cleanup['failure_operator'] == 'attention_backward_CPU_gradient_return_copy'
    assert cleanup['actual_failed_allocation_bytes'] == 134217728
    proof = G / 'reports/released_inputs_attention8_focused_CPU_candidate_v1.json'
    checks = load(proof)
    assert p.sha(proof) == 'cb2620cf86e0fe83866d16e8cea8e379ccd8780e46752585553927c86a5fe410'
    assert checks['actual_CPU_returncode'] == 0 and checks['actual_CPU_tests_passed'] == 3
    assert checks['CPU_outputs_all_QKV_gradients_exact_attention7'] and checks['four_head_accumulation_loop_exact_source_equal']
    assert checks['forward_same_inherited_function'] and not checks['CUDA_initialized']
    for relative, digest in checks['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    for absolute, digest in checks['raw_CPU'].items():
        assert p.sha(Path(absolute)) == digest
    OUT.mkdir()
    SUPPORT.mkdir()
    entry = G / 'adapters/qat_bf16_context32k_backward_v12.py'
    source = (G / 'adapters/qat_bf16_context32k_backward_v11.py').read_text().replace(
        'BF16CONTEXT32KBACKWARD11', 'BF16CONTEXT32KBACKWARD12').replace(
        'grpo-lab-bf16context32kbackward11.service', 'grpo-lab-bf16context32kbackward12.service').replace(
        'import qat_bf16_recomputed_policy_v8 as factory', 'import qat_bf16_recomputed_policy_v9 as factory')
    needle = '\n\ndef run():\n'
    gate = """
    # The independent review covers unchanged forward and accumulation math.
    # The routine storage/copy delta has a separate exact CPU and lifetime proof.
    delta_path = ROOT / gate['root_transfer_delta_proof_path']
    delta = json.loads(delta_path.read_text())
    if (hashlib.sha256(delta_path.read_bytes()).hexdigest() != gate['root_transfer_delta_proof_sha256']
            or delta.get('actual_CPU_returncode') != 0
            or not delta.get('CPU_outputs_all_QKV_gradients_exact_attention7')
            or not delta.get('four_head_accumulation_loop_exact_source_equal')
            or not delta.get('forward_same_inherited_function')):
        raise RuntimeError('Focused attention return-delta checks failed')
    for relative, expected in delta['source_sha256'].items():
        if hashlib.sha256((ROOT / relative).read_bytes()).hexdigest() != expected:
            raise RuntimeError(f'Attention return-delta source changed: {relative}')
"""
    assert source.count(needle) == 1
    source = source.replace(needle, '\n' + gate + needle)
    ast.parse(source)
    with entry.open('x') as stream: stream.write(source)
    dry = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), str(entry), '--dry-run'],
        cwd=R, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), capture_output=True, text=True, timeout=90)
    for suffix, content in [('stdout', dry.stdout), ('stderr', dry.stderr)]:
        with (OUT / ('actual_CPU_meta_v1.' + suffix)).open('x') as stream: stream.write(content)
    assert dry.returncode == 0, dry.stderr
    meta = json.loads(dry.stdout)
    assert meta['all_parameters_meta'] and not meta['CUDA_initialized'] and meta['sequence_tokens'] == 32768
    assert meta['base_parameter_dtype'] == 'torch.bfloat16'
    p.create(OUT / 'author_CPU_meta_v1.json', {'returncode': 0, 'actual': meta,
        'entry_sha256': p.sha(entry), 'stdout_sha256': p.sha(OUT / 'actual_CPU_meta_v1.stdout'),
        'stderr_sha256': p.sha(OUT / 'actual_CPU_meta_v1.stderr')})
    launcher = G / 'orchestration/launch_bf16_context32k_backward_v12.py'
    source = (G / 'orchestration/launch_bf16_context32k_backward_v11.py').read_text().replace(
        'BF16CONTEXT32KBACKWARD11', 'BF16CONTEXT32KBACKWARD12').replace(
        'BF16CONTEXT32KBACKWARD9/parent_capacity_terminal_cleanup_v1.json',
        'BF16CONTEXT32KBACKWARD11/parent_capacity_terminal_cleanup_v1.json').replace(
        '(8036,8037,29705,29708)', '(8036,8037,29708,29709)')
    ast.parse(source)
    with launcher.open('x') as stream: stream.write(source)
    manifest = json.loads(json.dumps(load(PRIOR / 'manifest.json')).replace('BF16CONTEXT32KBACKWARD11', 'BF16CONTEXT32KBACKWARD12'))
    manifest['command'] = [arg.replace('qat_bf16_context32k_backward_v11.py', 'qat_bf16_context32k_backward_v12.py').replace('--master-port=29708', '--master-port=29709') for arg in manifest['command']]
    manifest['resource_request']['ports'] = [29709]
    manifest['factory'] = 'qat_bf16_recomputed_policy_v9'
    manifest['repairs'] = 'Release unpacked Q/K/V before returned gradients; cast CPU FP32 K/V gradients to BF16 on CPU, then same-dtype device copy. Forward and four-head accumulation math unchanged.'
    manifest['status'] = 'root_prepared_one_actual32768_return_memory_diagnostic'
    manifest['prior_actual_failure_path'] = str((PRIOR / 'parent_capacity_terminal_cleanup_v1.json').relative_to(R))
    for relative, digest in checks['source_sha256'].items(): manifest['source_sha256'][relative] = digest
    manifest['source_sha256'][str(entry.relative_to(R))] = p.sha(entry)
    manifest['source_sha256'][str(proof.relative_to(R))] = p.sha(proof)
    p.create(OUT / 'manifest.json', manifest)
    support = json.loads(json.dumps(load(G / 'experiments/BF16CONTEXT32KBACKWARD11TELEMETRY1/manifest.json')).replace('BF16CONTEXT32KBACKWARD11', 'BF16CONTEXT32KBACKWARD12'))
    p.create(SUPPORT / 'manifest.json', support)
    packet = load(PRIOR / 'candidate_package.json')
    for relative, digest in packet['source_sha256'].items(): assert p.sha(R / relative) == digest, relative
    for relative, digest in checks['source_sha256'].items(): packet['source_sha256'][relative] = digest
    for path in [entry, launcher, proof, Path(__file__), PRIOR / 'parent_capacity_terminal_cleanup_v1.json', OUT / 'author_CPU_meta_v1.json', *map(Path, checks['raw_CPU'])]:
        packet['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    packet.update(id=manifest['id'], manifest_sha256=p.sha(OUT / 'manifest.json'),
        root_launcher_sha256=p.sha(launcher), telemetry_manifest_sha256=p.sha(SUPPORT / 'manifest.json'),
        previous_attempt_package_sha256=p.sha(PRIOR / 'candidate_package.json'))
    for relative, digest in packet['source_sha256'].items():
        target = OUT / 'candidate_sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(R / relative, target)
        target.chmod(0o400)
        assert p.sha(target) == digest
    p.create(OUT / 'candidate_package.json', packet)
    import launch_bf16_context32k_backward_v12 as launch
    launch.launch('f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702')
    owner = load(OUT / 'parent_owned_v1.json')
    p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    review = G / 'reports/capacity11_CPU_gradient_memory_focused_second_look_v1.json'
    for relative, digest in load(review)['source_sha256'].items(): assert p.sha(R / relative) == digest, relative
    p.create(OUT / 'parent_custom_backward_review_admission_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'invocation_id': owner['invocation_id'],
        'original_owner': owner, 'manifest_sha256': p.sha(OUT / 'manifest.json'), 'source_sha256': manifest['source_sha256'],
        'review_path': str(review.relative_to(R)), 'review_sha256': p.sha(review), 'optimizer_steps': 0,
        'root_transfer_delta_proof_path': str(proof.relative_to(R)), 'root_transfer_delta_proof_sha256': p.sha(proof),
        'fixed_gradient_comparison_gate_passed': False, 'actor_numerical_qualified': False,
        'scope': 'One actual 32768 capacity attempt. Reuse independent review7 for unchanged forward and four-head accumulation only. Attention8 storage/copy delta checked by exact CPU gradients and saved-hook input-storage lifetime. No new independent review claimed. Fixed gradient and actor numerical gates remain closed; zero optimizer steps.'})
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'delta': 'release_unpacked_inputs_and_CPU_cast_gradient_return'}))

if __name__ == '__main__': main()
