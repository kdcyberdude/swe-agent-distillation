"""Root-owned final V4 K6 update; default dry run creates nothing."""
import argparse
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import launch_context32k13_parent_v1 as c
p, lease = c.p, c.lease
PACKET = G / 'reports/resum_grpo_training_native_value_v4_CPU_candidate.json'
PACKET_SHA = '4f37115d9d47a1bac46a7eea40108d6d56ca47fb8e586c06221f49e1d3ee5a93'
REVIEW = G / 'reports/resum_grpo_training_native_value_v4_independent_source_review_v1.json'
REVIEW_SHA = '601585a230237b7652b3b5b9b4299a4084e6df83498958350a5f23e29411e145'
CAPACITY = G / 'reports/actual_factory25_fullmodel32768_backward_verified_v1.json'
CAPACITY_SHA = '41f3870d3971a0de14d2fc6f98b179cd80620e96886378f7015e29d520c253a5'
REGISTRY = G / 'orchestration/resum_grpo_training_native_value_admissions_v4.json'
LEARNER = G / 'adapters/resum_grpo_training_native_value_v4.py'
PARENT_PACKET = G / 'reports/launch_resum_native_K6_update_parent_v1_CPU_candidate.json'
BASE_SHA = '1b9b1d622a93f02c0d33f98e502f233b5d707443af6ddc464ed0bf5498506c20'


def link(path):
    return {'path': str(path), 'sha256': p.sha(path)}


def cpu_ready(spec):
    """Read saved native receipts once; no GPU, replay, model or optimizer."""
    sys.path.insert(0, str(G / 'adapters'))
    import resum_grpo_training_native_value_v4 as learner
    from types import SimpleNamespace
    args = SimpleNamespace(**spec)
    for name in ('rollouts', 'provenance', 'output', 'native_current_values', 'resume'):
        setattr(args, name, Path(getattr(args, name)).resolve() if getattr(args, name) else None)
    learner.configure_policy_factory(args.policy_factory)
    rollouts = learner.validate_rollouts(args.rollouts, args.policy_version, BASE_SHA, 32768)
    preparation = learner.verify_preparation(args.rollouts, args.provenance, BASE_SHA)
    rewards = [rollout.reward for rollout in rollouts]
    if len(set(rewards)) == 1:
        return {'status': 'genuine_zero_variance_no_update', 'rewards': rewards,
                'optimizer_steps': 0, 'native_values_read': False}
    learner.verify_native_values(args.native_current_values)
    differences = []
    for rollout in rollouts:
        for index, segment in enumerate(rollout.segments):
            current = learner._NATIVE_VALUES[(rollout.rollout_id, index)]
            behavior = [score for score, active in zip(segment.old_logprobs, segment.action_mask) if active]
            c.require(len(current) == len(behavior), 'Every original action must remain in the strict gate')
            differences.extend(abs(a - b) for a, b in zip(current, behavior, strict=True))
    c.require(len(differences) == learner._GROUP['actions'] and bool(differences)
        and all(math.isfinite(value) for value in differences)
        and sum(differences) / len(differences) <= .02 and max(differences) <= .1,
        'Complete fresh K6 independently recomputed CURRENT/behavior gate failed')
    gate = {'schema_version': 1, 'kind': 'resum_native_current_complete_K6_CPU_gate_v1',
        'status': 'pass', 'source_candidate': link(PACKET), 'prepared_rollouts': link(args.rollouts),
        'provenance': link(args.provenance), 'native_current_values': link(args.native_current_values),
        'complete_group_binding': preparation['complete_group_binding'], 'rewards': rewards,
        'original_rollout_ids': [rollout.rollout_id for rollout in rollouts],
        'calls': learner._GROUP['calls'], 'actions': len(differences),
        'nonempty_compaction_intervals': learner._GROUP['interval_count'],
        'mean_abs_error': sum(differences) / len(differences), 'max_abs_error': max(differences),
        'thresholds': {'mean_abs': .02, 'max_abs': .1}, 'every_original_attempt_retained': True,
        'behavior_scores_replaced': False, 'forced_sampling_scores_used_as_current': False,
        'density_basis': learner.HEAD_MODE, 'optimizer_steps': 0, 'GPU_actions': 0, 'HTTP_requests': 0}
    return {'status': 'complete_native_K6_strict_CPU_gate_pass', 'gate': gate,
            'runtime_contract': learner.runtime_contract(args)}


def capacity_gate(source):
    report = c.checked(CAPACITY, CAPACITY_SHA)
    c.require(report['actual_full_model_backward'] is True and report['all_six_actual_forward_backward_pass'] is True
        and report['combined_tokens'] == 32768 and report['optimizer_steps'] == 0
        and report['policy_factory'] == 'qat_bf16_recomputed_policy_v25'
        and report['all_adapter_gradients_finite'] is True and report['frozen_base_parameters_with_grad'] == 0,
        'Unchanged actual six-rank factory25 full32768 backward required')
    raw = c.source_links(report)
    artifact = G / 'experiments/BF16CONTEXT32KBACKWARD20'
    paths = [artifact / 'manifest.json', *(artifact / f'rank_{rank}_result.json' for rank in range(6))]
    for path in paths:
        c.require(raw.get(str(path.relative_to(R))) == p.sha(path), 'Actual capacity raw evidence changed')
    old_source = c.load(paths[0])['source_sha256']
    for relative, digest in old_source.items():
        if relative in source:
            c.require(source[relative] == digest, 'Capacity/update common source differs: ' + relative)
    for rank, path in enumerate(paths[1:]):
        row = c.load(path)
        c.require(row['rank'] == rank and row['sequence_tokens'] == 32768 and row['optimizer_steps'] == 0
            and row['capacity_factory'] == 'qat_bf16_recomputed_policy_v25'
            and row['gradients']['nonfinite_adapter_gradients'] == 0
            and row['frozen_base_sentinels_unchanged'] is True, 'Actual capacity rank failed')
    return {str(path.relative_to(R)): p.sha(path) for path in paths}


def build(args):
    packet = c.checked(PACKET, PACKET_SHA)
    review = c.checked(REVIEW, REVIEW_SHA)
    c.require(review['kind'] == 'resum_grpo_training_native_value_v4_source_review'
        and review['status'] == 'pass' and review['source_sha256'] == packet['source_sha256'],
        'Exact final V4 independent source review required')
    c.verify_pins(packet['source_sha256'])
    extras = capacity_gate(packet['source_sha256'])
    for path in (PACKET, REVIEW, CAPACITY, Path(__file__), Path(c.__file__),
                 G / 'orchestration/qatservicev90_eval_parent_support_v1.py', Path(lease.__file__)):
        extras[str(path.relative_to(R))] = p.sha(path)
    if not all((args.rollouts, args.provenance)):
        c.require(not args.execute, 'Execution requires exact actual prepared/provenance/native-values paths')
        return None, {'status': 'CPU_dispatch_dry_pending_actual_group', 'launch_admitted': False,
            'pending': ['actual complete mixed-reward K6 prepared/provenance/native-values paths'],
            'source_candidate': link(PACKET), 'source_review': link(REVIEW),
            'physical_gpu_indices': list(range(6)), 'factory': 'qat_bf16_recomputed_policy_v25',
            'cpu_threads': 24, 'host_RAM_bound_GiB': 192, 'port': 29798, 'timeout_seconds': 10800}
    artifact = G / 'experiments' / args.id
    c.require(args.id.isalnum() and args.id.startswith('RESUMNATIVEK6UPDATE')
        and args.policy_version != args.next_policy_version, 'Distinct root run/policy versions required')
    spec = {'rollouts': str(args.rollouts.resolve()), 'provenance': str(args.provenance.resolve()),
        'native_current_values': str(args.native_current_values.resolve()) if args.native_current_values else None,
        'output': str(artifact / 'updated'),
        'resume': str(args.resume.resolve()) if args.resume else None, 'base_sha256': BASE_SHA,
        'policy_version': args.policy_version, 'next_policy_version': args.next_policy_version,
        'policy_factory': 'qat_bf16_recomputed_policy_v25', 'learning_rate': 1e-5,
        'maximum_segment_tokens': 32768, 'backward_only': False, 'preflight': False}
    for name in ('rollouts', 'provenance', 'native_current_values', 'resume'):
        c.require(spec[name] is None or Path(spec[name]).is_relative_to(R), 'Actual input must be local')
    result = subprocess.run([str(R / 'benchmarks/.venv/bin/python'), str(Path(__file__)), '--cpu-ready'],
        input=json.dumps(spec), text=True, capture_output=True, timeout=1800,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
             'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Saved native complete-group CPU gate failed: ' + result.stderr)
    ready = json.loads(result.stdout)
    if ready['status'] == 'genuine_zero_variance_no_update':
        return None, {**ready, 'launch_admitted': False, 'GPU_launch_performed': False}
    command = [str(R / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29798', str(LEARNER), '--base',
        str(R / 'models/gemma-4-31b-it-qat-w4a16-ct')]
    for name in ('rollouts', 'provenance', 'native_current_values', 'output', 'policy_version',
                 'next_policy_version', 'base_sha256', 'policy_factory', 'learning_rate', 'maximum_segment_tokens'):
        command.extend(['--' + name.replace('_', '-'), str(spec[name])])
    if args.resume:
        command.extend(['--resume', spec['resume']])
    worker = ['/usr/bin/python3', str(Path(__file__)), '--release-worker', str(artifact), '--', *command]
    request = {'artifact_root': str(artifact), 'physical_gpu_indices': list(range(6)),
        'gpu_uuids': [gpu['uuid'] for gpu in c.load(G / 'inventory/hardware.json')['gpus'][:6]],
        'cpu_threads': 24, 'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
        'docker_slots': 0, 'ports': [29798], 'timeout_seconds': 10800, 'timeout_stop_seconds': 90,
        'disk_free_min_gib': 100, 'disk_output_quota_gib': 8,
        'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4}
    manifest = {'schema_version': 1, 'kind': 'resum_native_K6_update_parent_v1', 'id': args.id,
        'unit': 'grpo-lab-' + args.id.lower() + '.service', 'resource_request': request,
        'command': ['/usr/bin/env', '--chdir=' + str(R), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1',
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4', *worker],
        'source_sha256': {**packet['source_sha256'], **extras}, 'runtime_contract': ready['runtime_contract'],
        'optimizer_steps_authorized': 1, 'same_group_reuse': False,
        'every_original_attempt_call_action_retained': True, 'source_graph_stable_across_six_updates': True}
    return manifest, ready


def release_worker(artifact, command):
    c.require(artifact.is_relative_to(G / 'experiments') and command, 'Exact local release worker required')
    path = artifact / 'parent_worker_release_v1.json'
    deadline = time.monotonic() + 30
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(.05)
    release = c.load(path)
    owner = c.load(artifact / 'parent_owned_v1.json')
    manifest = c.load(artifact / 'manifest.json')
    c.require(release['root_authorized_once'] is True and release['invocation_id'] == os.environ.get('INVOCATION_ID')
        and owner['invocation_id'] == release['invocation_id'] and owner['main_pid'] == os.getpid()
        and owner['main_start_ticks'] == p.Ops().start_ticks(os.getpid())
        and release['owner_sha256'] == p.sha(artifact / 'parent_owned_v1.json')
        and release['registry_sha256'] == p.sha(REGISTRY)
        and release['manifest_sha256'] == p.sha(artifact / 'manifest.json')
        and command == manifest['command'][manifest['command'].index('--') + 1:],
        'Original root-owned source/registry/command release differs')
    os.execvpe(command[0], command, os.environ.copy())


def execute(manifest, ready):
    artifact = Path(manifest['resource_request']['artifact_root'])
    resources = c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700)
    p.create(artifact / 'manifest.json', manifest)
    p.create(artifact / 'parent_current_resources_v1.json', {**resources, 'no_swap': True,
        'resource_request': manifest['resource_request']})
    p.create(artifact / 'parent_complete_native_current_gate_v1.json', ready['gate'])
    prerequisites = {'tiled_cuda': link(CAPACITY), 'backward32k': link(CAPACITY),
        'natural_policy_parity': link(artifact / 'parent_complete_native_current_gate_v1.json'),
        'resources': link(artifact / 'parent_current_resources_v1.json')}
    source_review = {**c.load(REVIEW), 'runtime_contract': ready['runtime_contract'],
        'prerequisite_sha256': {key: value['sha256'] for key, value in prerequisites.items()},
        'source_review_reused': link(REVIEW), 'root_authorized_once': True}
    p.create(artifact / 'parent_bound_source_execution_review_v4.json', source_review)
    p.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': p.sha(artifact / 'manifest.json'), 'optimizer_steps_authorized': 1,
        'whole_group_native_current_strict_passed': True, 'factory25_full32768_backward_reused': link(CAPACITY)})
    def bind(owner):
        with lease.LOCK.open('a+') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            registry = c.load(REGISTRY) if REGISTRY.exists() else {
                'kind': 'resum_grpo_training_native_value_admissions_v4', 'admissions': {}}
            c.require(registry['kind'] == 'resum_grpo_training_native_value_admissions_v4'
                and str(artifact / 'updated') not in registry['admissions'], 'Fresh exact V4 output admission required')
            registry['admissions'][str(artifact / 'updated')] = {'status': 'approved', 'run_id': artifact.name,
                'unit': owner['unit'], 'invocation_id': owner['invocation_id'],
                'launcher_manifest_path': str(artifact / 'manifest.json'),
                'launcher_manifest_sha256': p.sha(artifact / 'manifest.json'),
                'source_sha256': c.load(PACKET)['source_sha256'], 'runtime_contract': ready['runtime_contract'],
                'prerequisites': prerequisites, 'independent_review': link(artifact / 'parent_bound_source_execution_review_v4.json'),
                'summary_fidelity_qualified': True, 'complete_group_binding': ready['gate']['complete_group_binding'],
                'policy_factory': 'qat_bf16_recomputed_policy_v25'}
            if REGISTRY.exists():
                lease.atomic_json(REGISTRY, registry)
            else:
                p.create(REGISTRY, registry)
    worker = manifest['command'][manifest['command'].index('/usr/bin/python3'):]
    command = worker[worker.index('--') + 1:]
    owner = c.launch_owned(manifest, artifact, bind, [worker, command,
        [str(R / 'benchmarks/.venv/bin/python'), *command]])
    try:
        p.create(artifact / 'parent_worker_release_v1.json', {'root_authorized_once': True,
            'invocation_id': owner['invocation_id'], 'owner_sha256': p.sha(artifact / 'parent_owned_v1.json'),
            'registry_sha256': p.sha(REGISTRY), 'manifest_sha256': p.sha(artifact / 'manifest.json')})
    except BaseException:
        c.cleanup(owner, artifact)
        raise
    return {'launched_once': True, 'original_owner': owner, 'optimizer_steps_authorized': 1,
            'whole_group_native_current_strict_passed': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--parent-packet-sha')
    parser.add_argument('--id', default='RESUMNATIVEK6UPDATE1')
    for name in ('rollouts', 'provenance', 'native-current-values', 'resume', 'release-worker'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--policy-version', default='base')
    parser.add_argument('--next-policy-version', default='native-p1')
    parser.add_argument('--cpu-ready', action='store_true')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.cpu_ready:
        c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'CPU ready must have no visible GPU')
        print(json.dumps(cpu_ready(json.load(sys.stdin))))
        return
    if args.release_worker:
        release_worker(args.release_worker.resolve(), args.command[1:] if args.command[:1] == ['--'] else args.command)
        return
    if args.execute:
        packet = c.checked(PARENT_PACKET, args.parent_packet_sha or '')
        c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False,
            'Exact CPU-qualified root launch packet required')
        c.verify_pins(packet['source_sha256'])
    manifest, ready = build(args)
    if manifest is None or not args.execute:
        print(json.dumps({**ready, 'launch_admitted': False, 'GPU_launch_performed': False,
            **({'command': manifest['command'], 'resource_request': manifest['resource_request']} if manifest else {})}))
        return
    print(json.dumps(execute(manifest, ready)), flush=True)


if __name__ == '__main__':
    main()
