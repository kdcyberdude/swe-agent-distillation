"""Root-only conditional K6 update18 dispatch with an actual-owner CPU release."""
import argparse
import copy
import json
import math
import os
from pathlib import Path
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k14_parent_v1 as c
p, lease = c.p, c.lease
PACKET = G / 'reports/qat_recomputed_serial_update_v18_CPU_candidate.json'
PACKET_SHA = '98c6a803ab90bd12a51080b584cd47b075c40bb0ae111573751e90e345902057'
TEMPLATE = G / 'reports/k6_matched_cast18_root_binding_template_v1.json'
TEMPLATE_SHA = '170e6d4514c9930498dce3e8a7fdda17a9664165942d5cfd19dc93a1aaf05d16'
BACKWARD = G / 'reports/actual_fullmodel32768_factory18_backward_verified_v1.json'
BACKWARD_OUT = G / 'experiments/BF16CONTEXT32KBACKWARD14'
O = G / 'experiments/K6MATCHEDCASTUPDATE18A'
REGISTRY = G / 'orchestration/recomputed_serial_learner_admissions_v18.json'


def backward_gate():
    report = c.load(BACKWARD)
    c.require(report.get('all_six_actual_forward_backward_pass') is True,
              'Actual factory18 all-six whole-model backward is required')
    pins = c.source_links(report)
    paths = [BACKWARD_OUT / 'manifest.json', *(BACKWARD_OUT / f'rank_{rank}_result.json' for rank in range(6))]
    for path in paths:
        c.require(pins.get(str(path.relative_to(R))) == p.sha(path), 'Missing actual whole-backward raw pin')
    manifest = c.load(paths[0]); c.verify_pins(manifest['source_sha256'])
    c.require(manifest['factory'] == 'qat_bf16_recomputed_policy_v18', 'Actual backward factory differs')
    for rank, path in enumerate(paths[1:]):
        row = c.load(path); grad = row['gradients']
        c.require(row.get('rank') == rank and row.get('status') == 'synthetic_capacity_backward_pass'
            and row.get('source_sha256') == manifest['source_sha256']
            and row.get('sequence_tokens') == 32768 and row.get('prompt_tokens') == 16384
            and row.get('action_tokens') == 16384 and row.get('optimizer_steps') == 0
            and row.get('capacity_factory') == 'qat_bf16_recomputed_policy_v18'
            and row.get('weighted_norm_count') == 361
            and row.get('unweighted_v_norm_count') == 60
            and row.get('bf16_reduced_precision_reduction') is False
            and row.get('frozen_base_sentinels_unchanged') is True
            and grad['frozen_base_parameters_with_grad'] == 0 and grad['nonfinite_adapter_gradients'] == 0
            and grad['lora_A_grad_norm'] == 0
            and all(math.isfinite(grad[key]) and grad[key] > 0 for key in ('q_lora_B_grad_norm', 'v_lora_B_grad_norm'))
            and math.isfinite(row['loss']), 'Actual full-model backward rank failed scope/gradient/base gate')
    return {**{str(path.relative_to(R)): p.sha(path) for path in paths}, str(BACKWARD.relative_to(R)): p.sha(BACKWARD)}


def build(require_actual=True):
    packet = c.checked(PACKET, PACKET_SHA); template = c.checked(TEMPLATE, TEMPLATE_SHA)
    c.require(packet['CPU_guards_passed'] == 5 and packet['source_count'] == len(packet['source_sha256']), 'Update CPU packet differs')
    c.verify_pins(packet['source_sha256'])
    runtime = packet['runtime_contract']
    c.require(runtime == template['actual_runtime_contract'] and runtime['kind'] == 'qat_recomputed_serial_update_v18'
        and runtime['prepared_sha256'] == p.sha(Path(packet['prepared_rollouts']['path']))
        and runtime['provenance_sha256'] == p.sha(Path(packet['prepared_provenance']['path']))
        and runtime['maximum_segment_tokens'] == 32768 and runtime['bf16_reduced_precision_reduction'] is False
        and runtime['learning_rate'] == 1e-5 and runtime['backward_only'] is False, 'Actual update runtime/input differs')
    basis, _ = c.build(require_actual=False)
    req = copy.deepcopy(basis['resource_request'])
    req.update(artifact_root=str(O), ports=[29738], timeout_seconds=7200)
    worker = ['/usr/bin/python3', str(Path(__file__).resolve()), '--release-worker', str(O), '--', *template['update_command_argv']]
    command = ['/usr/bin/env', '--chdir=' + str(R), 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'QAT_LAB_GPU_LEASE=1', 'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5',
        'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *worker]
    source = dict(packet['source_sha256'])
    for path in (PACKET, TEMPLATE, Path(__file__), Path(c.__file__),
                 G / 'orchestration/qatservicev90_eval_parent_support_v1.py', G / 'orchestration/lease_run_parallel_v1.py'):
        source[str(path.relative_to(R))] = p.sha(path)
    if require_actual:
        _, pins = c.norm_gate(); source.update(pins); source.update(backward_gate())
    manifest = {'schema_version': 1, 'id': O.name, 'unit': 'grpo-lab-k6matchedcastupdate18a.service',
        'command': command, 'source_sha256': source, 'resource_request': req,
        'combined_tokens': 32768, 'K': 6, 'runtime_contract': runtime,
        'all_action_audit_required_before_optimizer': True, 'one_optimizer_step_if_all_actions_pass': True}
    return manifest, packet, template, worker


def release_worker(artifact, command):
    c.require(artifact == O and command, 'Exact root update worker scope required')
    release = artifact / 'parent_worker_release_v1.json'
    deadline = time.monotonic() + 30
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(.05)
    row = c.load(release); owner = c.load(artifact / 'parent_owned_v1.json')
    c.require(row.get('root_authorized_once') is True and row['invocation_id'] == os.environ.get('INVOCATION_ID')
        and owner['invocation_id'] == row['invocation_id'] and owner['main_pid'] == os.getpid()
        and owner['main_start_ticks'] == p.Ops().start_ticks(os.getpid())
        and row['owner_sha256'] == p.sha(artifact / 'parent_owned_v1.json')
        and row['registry_sha256'] == p.sha(REGISTRY)
        and row['manifest_sha256'] == p.sha(artifact / 'manifest.json'), 'Root actual-owner release differs')
    manifest = c.load(artifact / 'manifest.json')
    c.require(command == manifest['command'][manifest['command'].index('--') + 1:], 'Exact root learner command changed')
    os.execvpe(command[0], command, os.environ.copy())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--release-worker', type=Path)
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.release_worker:
        release_worker(args.release_worker, args.command[1:] if args.command[:1] == ['--'] else args.command)
        return
    manifest, packet, template, worker = build(require_actual=args.execute)
    if not args.execute:
        print(json.dumps({'status': 'CPU_dispatch_dry_run_only', 'id': O.name,
            'core_source_count': len(packet['source_sha256']), 'pending_backward': str(BACKWARD),
            'runtime': packet['runtime_contract']['kind'], 'launch_admitted': False}))
        return
    c.require(not REGISTRY.exists(), 'Create-only update18 registry already exists')
    c.require(not (O / 'updated').exists() and not (O / 'updated.partial').exists(), 'Consumed update output already exists')
    resources = c.live_preflight(manifest, O)
    O.mkdir(mode=0o700)
    p.create(O / 'manifest.json', manifest); mh = p.sha(O / 'manifest.json')
    p.create(O / 'parent_current_resources_v1.json', {**resources, 'resource_request': manifest['resource_request'], 'no_swap': True})
    links = {'tiled_cuda': {'path': str(BACKWARD), 'sha256': p.sha(BACKWARD)},
        'natural_policy_parity': {'path': str(c.NORM), 'sha256': p.sha(c.NORM)},
        'resources': {'path': str(O / 'parent_current_resources_v1.json'), 'sha256': p.sha(O / 'parent_current_resources_v1.json')},
        'backward32k': {'path': str(BACKWARD), 'sha256': p.sha(BACKWARD)}}
    review = copy.deepcopy(template['execution_review_template'])
    review.update(status='pass', source_sha256=packet['source_sha256'], runtime_contract=packet['runtime_contract'],
        prerequisite_sha256={name: link['sha256'] for name, link in links.items()}, author='/root',
        review_scope='Root binds exact reused unchanged scheduling/objective/audit/export/restore reviews plus actual newnorm251-score and whole32768CUDA proofs. No fresh independent review claimed; tiled_cuda is actual whole-policy attention8 CUDA execution, not a new bitwise gradient comparison.')
    p.create(O / 'parent_exact_execution_review_reuse_v1.json', review)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True, 'manifest_sha256': mh,
        'actual_norm_gate_passed': True, 'actual_changed_math_full32768_backward_passed': True,
        'all44754_action_core_audit_still_required_before_optimizer': True})
    output = str(O / 'updated')
    def bind(owner):
        record = copy.deepcopy(template['admission_registry_template']['admissions'][output])
        record.update(status='approved', invocation_id=owner['invocation_id'],
            launcher_manifest_path=str(O / 'manifest.json'), launcher_manifest_sha256=mh,
            prerequisites=links, independent_review={'path': str(O / 'parent_exact_execution_review_reuse_v1.json'),
                'sha256': p.sha(O / 'parent_exact_execution_review_reuse_v1.json')})
        p.create(REGISTRY, {'kind': 'recomputed_serial_learner_admissions_v1', 'admissions': {output: record}})
    tail = template['update_command_argv']
    allowed = [worker, tail, [str(R / 'benchmarks/.venv/bin/python'), *tail]]
    owner = c.launch_owned(manifest, O, bind, allowed)
    try:
        p.create(O / 'parent_worker_release_v1.json', {'root_authorized_once': True,
            'invocation_id': owner['invocation_id'], 'owner_sha256': p.sha(O / 'parent_owned_v1.json'),
            'registry_sha256': p.sha(REGISTRY), 'manifest_sha256': mh})
    except BaseException:
        c.cleanup(owner, O)
        raise
    print(json.dumps({'launched_once': True, 'original_owner': owner,
        'core_all_actions_gate_required_before_step': True}), flush=True)


if __name__ == '__main__':
    main()
