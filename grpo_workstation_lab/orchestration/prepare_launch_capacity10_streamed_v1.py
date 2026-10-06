"""One actual32768 trial of streamed forward assembly and unchanged backward5."""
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
PRIOR = G / 'experiments/BF16CONTEXT32KBACKWARD9'
OUT = G / 'experiments/BF16CONTEXT32KBACKWARD10'
SUPPORT = G / 'experiments/BF16CONTEXT32KBACKWARD10TELEMETRY1'


def main():
    cleanup = load(PRIOR / 'parent_capacity_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['original_workers_absent']
    assert cleanup['failure_operator'] == 'checkpoint_recompute_attention_output_cat'
    assert cleanup['actual_failed_allocation_bytes'] == 1073741824
    controls = G / 'experiments/STREAMEDATTENTION_CPU6'
    stderr = (controls / 'actual_CPU_controls_v1.stderr').read_text()
    assert 'Ran 2 tests' in stderr and stderr.rstrip().endswith('OK')
    delta = [G / 'adapters/gemma_tiled_efficient_training_v6.py',
        G / 'adapters/qat_bf16_recomputed_policy_v7.py',
        G / 'tests/test_gemma_streamed_attention_v6.py']
    proof = controls / 'author_CPU_controls_v1.json'
    p.create(proof, {'utc': datetime.now(timezone.utc).isoformat(), 'returncode': 0,
        'tests': 2, 'matching_forward_and_QKV_gradients_exact': True,
        'backward_function_identity_unchanged_v5': True, 'CUDA_initialized': False,
        'source_sha256': {str(path.relative_to(R)): p.sha(path) for path in delta},
        'stdout_sha256': p.sha(controls / 'actual_CPU_controls_v1.stdout'),
        'stderr_sha256': p.sha(controls / 'actual_CPU_controls_v1.stderr'),
        'full32768_backward_qualified': False, 'optimizer_steps': 0})
    OUT.mkdir()
    SUPPORT.mkdir()
    entry = G / 'adapters/qat_bf16_context32k_backward_v10.py'
    original_entry = G / 'adapters/qat_bf16_context32k_backward_v9.py'
    source = original_entry.read_text().replace('BF16CONTEXT32KBACKWARD9', 'BF16CONTEXT32KBACKWARD10').replace(
        'grpo-lab-bf16context32kbackward9.service', 'grpo-lab-bf16context32kbackward10.service').replace(
        'import qat_bf16_recomputed_policy_v6 as factory', 'import qat_bf16_recomputed_policy_v7 as factory')
    ast.parse(source)
    with entry.open('x') as stream:
        stream.write(source)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    dry = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), str(entry), '--dry-run'],
        cwd=R, env=env, capture_output=True, text=True, timeout=90)
    with (OUT / 'actual_CPU_meta_v1.stdout').open('x') as stream:
        stream.write(dry.stdout)
    with (OUT / 'actual_CPU_meta_v1.stderr').open('x') as stream:
        stream.write(dry.stderr)
    assert dry.returncode == 0, dry.stderr
    meta = json.loads(dry.stdout)
    assert meta['all_parameters_meta'] and not meta['CUDA_initialized']
    assert meta['sequence_tokens'] == 32768 and meta['base_parameter_dtype'] == 'torch.bfloat16'
    p.create(OUT / 'author_CPU_meta_v1.json', {'returncode': dry.returncode, 'actual': meta,
        'entry_sha256': p.sha(entry), 'stdout_sha256': p.sha(OUT / 'actual_CPU_meta_v1.stdout'),
        'stderr_sha256': p.sha(OUT / 'actual_CPU_meta_v1.stderr')})
    launcher = G / 'orchestration/launch_bf16_context32k_backward_v10.py'
    source = (G / 'orchestration/launch_bf16_context32k_backward_v9.py').read_text().replace(
        'BF16CONTEXT32KBACKWARD9', 'BF16CONTEXT32KBACKWARD10').replace(
        'BF16CONTEXT32KBACKWARD8/parent_capacity_terminal_cleanup_v1.json',
        'BF16CONTEXT32KBACKWARD9/parent_capacity_terminal_cleanup_v1.json').replace(
        '(8036,8037,29703,29704)', '(8036,8037,29704,29705)')
    source = source.replace("    p.create(O/'parent_focused_verification_v1.json'", 
        "    assert load(G/'experiments/STREAMEDATTENTION_CPU6/author_CPU_controls_v1.json')['returncode'] == 0\n    p.create(O/'parent_focused_verification_v1.json'")
    source = source.replace("'norm_CPU_outputs_gradients_pass':True,", 
        "'streamed_forward_CPU_outputs_gradients_exact':True,'streamed_forward_CPU_proof_sha256':p.sha(G/'experiments/STREAMEDATTENTION_CPU6/author_CPU_controls_v1.json'),'norm_CPU_outputs_gradients_pass':True,")
    ast.parse(source)
    with launcher.open('x') as stream:
        stream.write(source)
    manifest = json.loads(json.dumps(load(PRIOR / 'manifest.json')).replace('BF16CONTEXT32KBACKWARD9', 'BF16CONTEXT32KBACKWARD10'))
    manifest['command'] = [arg.replace('qat_bf16_context32k_backward_v9.py', 'qat_bf16_context32k_backward_v10.py').replace(
        '--master-port=29704', '--master-port=29705') for arg in manifest['command']]
    manifest['resource_request']['ports'] = [29705]
    for path in [*delta, entry, proof]:
        manifest['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    manifest['prior_actual_failure_path'] = str((PRIOR / 'parent_capacity_terminal_cleanup_v1.json').relative_to(R))
    manifest['repairs'] = 'Stream identical attention4 tiles directly into one final output buffer; inherit unchanged independently reviewed backward5. Keep expandable allocator.'
    manifest['status'] = 'root_prepared_one_streamed_forward_capacity_diagnostic'
    p.create(OUT / 'manifest.json', manifest)
    support = json.loads(json.dumps(load(G / 'experiments/BF16CONTEXT32KBACKWARD9TELEMETRY1/manifest.json')).replace(
        'BF16CONTEXT32KBACKWARD9', 'BF16CONTEXT32KBACKWARD10'))
    p.create(SUPPORT / 'manifest.json', support)
    packet = load(PRIOR / 'candidate_package.json')
    for relative, digest in packet['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    for path in [*delta, entry, launcher, proof, Path(__file__), PRIOR / 'parent_capacity_terminal_cleanup_v1.json',
            OUT / 'author_CPU_meta_v1.json', controls / 'actual_CPU_controls_v1.stdout', controls / 'actual_CPU_controls_v1.stderr']:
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
    import launch_bf16_context32k_backward_v10 as launch
    launch.launch('f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702')
    owner = load(OUT / 'parent_owned_v1.json')
    p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    review = G / 'reports/capacity5_backward_memory_focused_second_look_v1.json'
    for relative, digest in load(review)['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    p.create(OUT / 'parent_custom_backward_review_admission_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'invocation_id': owner['invocation_id'],
        'original_owner': owner, 'manifest_sha256': p.sha(OUT / 'manifest.json'),
        'source_sha256': manifest['source_sha256'], 'review_path': str(review.relative_to(R)),
        'review_sha256': p.sha(review), 'optimizer_steps': 0,
        'root_forward_CPU_proof_sha256': p.sha(proof),
        'scope': 'One actual32768 synthetic capacity attempt: unchanged backward5 source review reused; streamed forward assembly root checked with exact CPU output/gradient proof. No actor or optimizer qualification.'})
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'delta': 'stream_forward_tiles_into_final_buffer'}))


if __name__ == '__main__':
    main()
