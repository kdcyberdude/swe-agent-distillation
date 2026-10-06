"""One allocator-only retry of actual32768 backward after saved SDPA OOM."""
import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
load = lambda path: json.loads(path.read_text())
O7 = G / 'experiments/BF16CONTEXT32KBACKWARD7'
O8 = G / 'experiments/BF16CONTEXT32KBACKWARD8'
S8 = G / 'experiments/BF16CONTEXT32KBACKWARD8TELEMETRY1'


def main():
    cleanup = load(O7 / 'parent_capacity_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['failure_operator'] == 'at::native::_efficient_attention_backward'
    O8.mkdir()
    S8.mkdir()
    entry7 = G / 'adapters/qat_bf16_context32k_backward_v7.py'
    entry8 = G / 'adapters/qat_bf16_context32k_backward_v8.py'
    source = entry7.read_text().replace('BF16CONTEXT32KBACKWARD7', 'BF16CONTEXT32KBACKWARD8').replace(
        'grpo-lab-bf16context32kbackward7.service', 'grpo-lab-bf16context32kbackward8.service')
    assert source.replace('BF16CONTEXT32KBACKWARD8', 'BF16CONTEXT32KBACKWARD7').replace(
        'grpo-lab-bf16context32kbackward8.service', 'grpo-lab-bf16context32kbackward7.service') == entry7.read_text()
    ast.parse(source)
    with entry8.open('x') as stream:
        stream.write(source)
    launcher7 = G / 'orchestration/launch_bf16_context32k_backward_v7.py'
    launcher8 = G / 'orchestration/launch_bf16_context32k_backward_v8.py'
    source = launcher7.read_text().replace('BF16CONTEXT32KBACKWARD7', 'BF16CONTEXT32KBACKWARD8').replace(
        'BF16CONTEXT32KBACKWARD6/parent_capacity_terminal_cleanup_v1.json',
        'BF16CONTEXT32KBACKWARD7/parent_capacity_terminal_cleanup_v1.json').replace(
        '(8036,8037,29699,29702)', '(8036,8037,29702,29703)')
    ast.parse(source)
    with launcher8.open('x') as stream:
        stream.write(source)
    manifest = json.loads(json.dumps(load(O7 / 'manifest.json')).replace('BF16CONTEXT32KBACKWARD7', 'BF16CONTEXT32KBACKWARD8'))
    manifest['command'] = [arg.replace('qat_bf16_context32k_backward_v7.py', 'qat_bf16_context32k_backward_v8.py').replace(
        '--master-port=29702', '--master-port=29703') for arg in manifest['command']]
    manifest['command'].insert(1, 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True')
    manifest['resource_request']['ports'] = [29703]
    manifest['source_sha256'][str(entry8.relative_to(R))] = p.sha(entry8)
    manifest['prior_actual_failure_path'] = str((O7 / 'parent_capacity_terminal_cleanup_v1.json').relative_to(R))
    manifest['repairs'] = 'Allocator-only experiment: expandable_segments:True. Same factory6/attention5/norm5/loss/BF16/32768 math; previous efficient SDPA backward512MiBOOM with1.29GiB reserved unallocated.'
    manifest['status'] = 'root_prepared_one_allocator_diagnostic'
    p.create(O8 / 'manifest.json', manifest)
    support = json.loads(json.dumps(load(G / 'experiments/BF16CONTEXT32KBACKWARD7TELEMETRY1/manifest.json')).replace(
        'BF16CONTEXT32KBACKWARD7', 'BF16CONTEXT32KBACKWARD8'))
    p.create(S8 / 'manifest.json', support)
    packet = load(O7 / 'candidate_package.json')
    for relative, digest in packet['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    for path in (entry8, launcher8, O7 / 'parent_capacity_terminal_cleanup_v1.json'):
        packet['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    packet.update(id=manifest['id'], manifest_sha256=p.sha(O8 / 'manifest.json'),
        root_launcher_sha256=p.sha(launcher8), previous_attempt_package_sha256=p.sha(O7 / 'candidate_package.json'))
    for relative, digest in packet['source_sha256'].items():
        target = O8 / 'candidate_sources' / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(R / relative, target)
        target.chmod(0o400)
        assert p.sha(target) == digest
    p.create(O8 / 'candidate_package.json', packet)
    p.create(O8 / 'parent_allocator_delta_check_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'entry_math_identical': True,
        'changed_allocator_environment': 'expandable_segments:True',
        'actual_prior_operator': cleanup['failure_operator'], 'fixed_context': 32768,
        'new_Bugbot_review_requested': False, 'review_reuse_reason': 'all relevant model/gradient source bytes unchanged',
        'fallback_if_same_operator_fails': 'reduce backward query-head group only after inspecting new trace',
        'optimizer_steps': 0})
    import launch_bf16_context32k_backward_v8 as launch8
    launch8.launch('f2204cea3a50eadba6ac03b03f723e56440954af17746ecd07dd15c7999bf702')
    owner = load(O8 / 'parent_owned_v1.json')
    p.identity(p.Ops(), owner['unit'], owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    review = G / 'reports/capacity5_backward_memory_focused_second_look_v1.json'
    for relative, digest in load(review)['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    p.create(O8 / 'parent_custom_backward_review_admission_v1.json', {
        'utc': datetime.now(timezone.utc).isoformat(), 'invocation_id': owner['invocation_id'],
        'original_owner': owner, 'manifest_sha256': p.sha(O8 / 'manifest.json'),
        'source_sha256': manifest['source_sha256'], 'review_path': str(review.relative_to(R)),
        'review_sha256': p.sha(review), 'optimizer_steps': 0,
        'scope': 'One root-authorized allocator-only full32768 capacity attempt; source review reused'})
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'allocator_only_delta': True}))


if __name__ == '__main__':
    main()
