"""Unwired ROOT-only candidate cycle against the independently closed baseline.

Anonymous backing creation, one owned GPU0 packing child, six-rank update and
six distinct restore workers are all charged to the candidate timer. No real
training checkpoint, iteration counter or registry is changed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from types import FunctionType

ENTRY_STARTED = time.monotonic_ns()
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import launch_BASE_cache_matched_cycle_parent_v2 as original
import BASE_reuse_actual_closed_baseline_v1 as history
import qatservicev90_eval_parent_support_v1 as owned

EXECUTION_SOURCES = (
    'orchestration/BASE_reuse_actual_closed_baseline_v1.py',
    'orchestration/launch_BASE_shared_host_cycle_parent_v1.py',
    'orchestration/shared_frozen_memfd_backing_v1.py',
    'orchestration/shared_frozen_memfd_backing_v2.py',
    'adapters/shared_frozen_native_provider_v1.py',
    'adapters/qat_native_marlin_shared_host_dense_vjp_v1.py',
    'adapters/qat_bf16_recomputed_policy_v25_shared_host_frozen_v1.py',
    'adapters/BASE_shared_host_backward_comparison_v1.py',
    'adapters/BASE_shared_host_cycle_common_v1.py',
    'adapters/BASE_shared_host_cycle_worker_v1.py')


def raw(record, *, sort_keys=True):
    return (json.dumps(record, sort_keys=sort_keys, indent=2) + '\n').encode()


def link(path):
    return {'path': str(path), 'sha256': history.stream_sha(path)}


def timeless_baseline(verified):
    return {key: value for key, value in verified.items()
        if key != 'validation_elapsed_seconds_charge_to_future_candidate'}


def make_plan():
    import qat_bf16_recomputed_policy_v25 as factory
    import shared_frozen_native_provider_v1 as provider
    policy = factory.make_policy(provider.native.BASE)
    specs = {name + '.weight': module._actor_native_marlin_spec
        for name, module in policy.named_modules() if hasattr(module, '_actor_native_marlin_spec')}
    plan = provider.layout_from_original_specs(specs,
        provider.native.checkpoint_header(provider.native.BASE / 'model.safetensors'))
    del policy
    return plan


def build(identity):
    import BASE_shared_host_cycle_common_v1 as common
    if identity != 'RESUMBASESHARED1':
        raise ValueError('Only the first isolated shared-host candidate is admitted')
    verified = history.verify_baseline()
    baseline, plan = timeless_baseline(verified), make_plan()
    artifact = LAB / 'experiments' / identity
    payloads = {artifact / 'historical_baseline_access_v1.json': baseline,
        artifact / 'shared_backing_plan_v1.json': plan}
    pins = dict(verified['source_and_raw_proofs'])
    for relative in EXECUTION_SOURCES:
        path = LAB / relative
        pins[str(path.relative_to(ROOT))] = history.stream_sha(path)
    for path, value in payloads.items():
        pins[str(path.relative_to(ROOT))] = hashlib.sha256(raw(value,
            sort_keys=path.name != 'shared_backing_plan_v1.json')).hexdigest()
    def future(path):
        return {'path': str(path), 'sha256': pins[str(path.relative_to(ROOT))]}
    unit = 'grpo-lab-' + identity.lower() + '.service'
    coordinator = ['/usr/bin/python3', str(Path(__file__).resolve()), '--coordinator',
        '--manifest', str(artifact / 'manifest.json')]
    builder = [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()),
        '--build-packed', '--manifest', str(artifact / 'manifest.json')]
    old = verified['manifest']
    request = {**old['resource_request'], 'artifact_root': str(artifact),
        'ports': [29806, 29807], 'timeout_seconds': 10800,
        'disk_output_quota_gib': 8}
    manifest = {key: old[key] for key in ('benchmark_prepared_rollouts', 'benchmark_provenance',
        'benchmark_native_current_values', 'first_cycle_receipt', 'resolved_control_verdict',
        'branch_backend', 'current_model_identity', 'collection_cost')}
    manifest.update(schema_version=1, kind=common.KIND, id=identity, unit=unit,
        resource_request=request, source_sha256=dict(sorted(pins.items())),
        diagnostic_runtime_profile=common.PROFILE, coordinator_command=coordinator,
        shared_gpu_builder_command=builder, shared_native_prepared_GPU_builder_authorized=True,
        historical_baseline_access=future(artifact / 'historical_baseline_access_v1.json'),
        shared_backing_plan=future(artifact / 'shared_backing_plan_v1.json'),
        shared_backing_ready_path=str(artifact / 'shared_backing_ready_v1.json'),
        root_restore_evaluation_authorized=True, diagnostic_optimizer_steps_per_arm=1,
        comparison_branches=[common.ARM], comparison_tolerance=None,
        selected_original_calls=144, partial_workload=False,
        production_admission=False, optimizer_admission=False, input_consumption=False,
        candidate_checkpoint_consumption=False, real_training_registry_mutation=False,
        real_campaign_iteration_counter_mutation=False,
        command=['/usr/bin/env', '--chdir=' + str(ROOT), 'CUDA_DEVICE_ORDER=PCI_BUS_ID',
            'CUDA_VISIBLE_DEVICES=0,1,2,3,4,5', 'QAT_LAB_GPU_LEASE=1',
            'CUBLAS_WORKSPACE_CONFIG=:4096:8', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
            'PYTHONDONTWRITEBYTECODE=1',
            'PYTHONPATH=' + str(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages'),
            'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True', *coordinator])
    return manifest, payloads


def review_gate(manifest):
    packet = original.c.checked(Path(manifest['diagnostic_source_packet']['path']),
        manifest['diagnostic_source_packet']['sha256'])
    review = original.c.checked(Path(manifest['diagnostic_source_review']['path']),
        manifest['diagnostic_source_review']['sha256'])
    if not (packet['kind'] == 'BASE_shared_host_cycle_v1_CPU_candidate'
            and packet['CPU_checks_status'] == 'pass'
            and review['kind'] == 'BASE_shared_host_cycle_v1_independent_source_review'
            and review['status'] == 'pass_CPU_source_scope_only'
            and review['reviewed_packet'] == manifest['diagnostic_source_packet']
            and packet['source_sha256'] == review['source_sha256']
            and all(str((LAB / name).relative_to(ROOT)) in packet['source_sha256']
                for name in EXECUTION_SOURCES)
            and all(manifest['source_sha256'].get(k) == v for k, v in packet['source_sha256'].items())):
        raise RuntimeError('Exact independent combined candidate source review required')


def creator_row():
    return {'pid': os.getpid(), 'start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'cmdline': owned.command_line(os.getpid()), 'invocation_id': os.environ['INVOCATION_ID'],
        'control_group': Path('/proc/self/cgroup').read_text().strip().removeprefix('0::')}


def wait_file(path, timeout=30):
    deadline = time.monotonic() + timeout
    while not path.is_file() and time.monotonic() < deadline:
        time.sleep(.1)
    if not path.is_file():
        raise RuntimeError('Owned publication deadline exceeded: ' + str(path))


def build_packed(path):
    import torch
    import shared_frozen_native_provider_v1 as provider
    manifest = json.loads(path.read_text()); artifact = path.parent
    wait_file(artifact / 'shared_gpu_builder_owned_v1.json')
    owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
    plan = original.c.checked(Path(manifest['shared_backing_plan']['path']), manifest['shared_backing_plan']['sha256'])
    fd_links = json.loads((artifact / 'shared_backing_creator_fds_v1.json').read_text())['fd_links']
    writer = provider.BorrowedPackedCreator(plan, fd_links['packed'], owner)
    try:
        result = provider.build_prepared_creator(writer, plan, torch.device('cuda', 0), manifest, owner,
            link(artifact / 'parent_admission_v1.json'), link(artifact / 'shared_gpu_builder_owned_v1.json'))
        torch.cuda.synchronize()
        owned.create(artifact / 'shared_packed_build_v1.json', {
            'kind': 'shared_frozen_native_packed_build_v1', 'source_sha256': manifest['source_sha256'],
            'owner': owner, 'plan': manifest['shared_backing_plan'], 'creator': creator_row(),
            'builder': link(artifact / 'shared_gpu_builder_owned_v1.json'),
            'GPUauthorization': True, 'raw_hashes': result})
    finally:
        writer.close()


def start_child(command, manifest, *, builder=False):
    env = {**os.environ, **({'CUDA_VISIBLE_DEVICES': '0'} if builder else {})}
    process = subprocess.Popen(command, env=env)
    if builder:
        deadline = time.monotonic() + 5
        while not Path(f'/proc/{process.pid}/cmdline').read_bytes() and time.monotonic() < deadline:
            time.sleep(.01)
        started = {'pid': process.pid,
            'start_ticks': owned.Ops().start_ticks(process.pid), 'cmdline': command,
            'invocation_id': os.environ['INVOCATION_ID'],
            'control_group': Path('/proc/self/cgroup').read_text().strip().removeprefix('0::'),
            'manifest_sha256': owned.sha(Path(manifest['resource_request']['artifact_root']) / 'manifest.json')}
        owned.create(Path(manifest['resource_request']['artifact_root']) / 'shared_gpu_builder_owned_v1.json', started)
    return process


def wait_child(process, manifest):
    code = process.wait(timeout=manifest['resource_request']['timeout_seconds'] - 90)
    if code:
        raise RuntimeError(f'Owned child exited {code}: {process.args}')


def run_child(command, manifest):
    wait_child(start_child(command, manifest), manifest)


def close_owned_children(owner):
    """Close only inspected epochs in this coordinator's exact owned cgroup."""
    ops = owned.Ops()
    current = owned.identity(ops, owner['unit'], [owner['cmdline']], invocation=owner['invocation_id'])
    if any(current[key] != owner[key] for key in ('main_pid', 'main_start_ticks', 'control_group')):
        raise RuntimeError('Coordinator identity changed before child cleanup')
    started = time.monotonic(); signaled = set(); rows = []
    while children := ops.cgroup_pids(owner['control_group']) - {owner['main_pid']}:
        elapsed = time.monotonic() - started
        if elapsed > 20:
            raise RuntimeError('Exact owned children remain after bounded cleanup')
        requested = signal.SIGKILL if elapsed >= 10 else signal.SIGTERM
        for pid in children:
            epoch = ops.start_ticks(pid)
            if epoch is None or (pid, epoch, requested) in signaled:
                continue
            try:
                descriptor = os.pidfd_open(pid)
                try:
                    if ops.start_ticks(pid) != epoch or pid not in ops.cgroup_pids(owner['control_group']):
                        continue
                    row = {'pid': pid, 'start_ticks': epoch, 'cmdline': ops.cmdline(pid),
                        'signal': requested.name}
                    signal.pidfd_send_signal(descriptor, requested)
                    rows.append(row); signaled.add((pid, epoch, requested))
                finally:
                    os.close(descriptor)
            except (ProcessLookupError, FileNotFoundError):
                continue
        time.sleep(.1)
    return {'owner': owner, 'signaled_epochs': rows, 'owned_children_gone': True}


def coordinator(path):
    started = ENTRY_STARTED
    import BASE_shared_host_cycle_common_v1 as common
    import shared_frozen_native_provider_v1 as provider
    from shared_frozen_memfd_backing_v2 import FrozenMemfdBacking
    manifest = json.loads(path.read_text()); artifact = path.parent
    review_gate(manifest)
    wait_file(artifact / 'parent_owned_v1.json')
    owner = json.loads((artifact / 'parent_owned_v1.json').read_text())
    if owner['main_pid'] != os.getpid():
        raise RuntimeError('Coordinator must be the originally launched MainPID')
    common.coordinator_owner_gate(manifest, owner)
    baseline = history.verify_baseline()
    if timeless_baseline(baseline) != original.c.checked(Path(manifest['historical_baseline_access']['path']),
            manifest['historical_baseline_access']['sha256']):
        raise RuntimeError('Original historical baseline changed after CPU admission')
    plan = original.c.checked(Path(manifest['shared_backing_plan']['path']), manifest['shared_backing_plan']['sha256'])
    backing = FrozenMemfdBacking(plan['lengths'], plan['layout'])
    backing_closed = False
    try:
        fd_links = {}
        for region in ('dense', 'packed'):
            fd = backing.fileno(region); info = os.fstat(fd)
            fd_links[region] = {'path': f'/proc/{os.getpid()}/fd/{fd}',
                'fstat': [info.st_dev, info.st_ino, info.st_size]}
        owned.create(artifact / 'shared_backing_creator_fds_v1.json', {'owner': owner, 'fd_links': fd_links})
        builder = start_child(manifest['shared_gpu_builder_command'], manifest, builder=True)
        dense = provider.build_dense_creator(backing, plan, provider.native.BASE)
        owned.create(artifact / 'shared_dense_build_v1.json', {'kind': 'shared_frozen_native_dense_build_v1',
            'source_sha256': manifest['source_sha256'], 'owner': owner,
            'plan': manifest['shared_backing_plan'], 'creator': creator_row(), 'raw_hashes': dense})
        wait_child(builder, manifest)
        backing.seal()
        owned.create(Path(manifest['shared_backing_ready_path']), {'kind': 'shared_frozen_native_backing_READY_v1',
            'source_sha256': manifest['source_sha256'], 'owner': owner, 'plan': manifest['shared_backing_plan'],
            'fd_links': fd_links, 'all_four_seals': True,
            'build_receipts': {'dense': link(artifact / 'shared_dense_build_v1.json'),
                'packed': link(artifact / 'shared_packed_build_v1.json')}})
        arm = artifact / common.ARM; arm.mkdir(mode=0o700)
        rows, closures = {}, {}
        for phase, port in (('update', 29806), ('restore', 29807)):
            output = arm / phase; output.mkdir(mode=0o700)
            run_child([str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--nproc-per-node=6', '--max-restarts=0',
                '--master-addr=127.0.0.1', '--master-port=' + str(port),
                str(LAB / 'adapters/BASE_shared_host_cycle_worker_v1.py'), '--manifest', str(path), '--phase', phase], manifest)
            check = FunctionType(original.require_phase_rows.__code__,
                {**original.require_phase_rows.__globals__, 'PROFILE': common.PROFILE})
            rows[phase], rank_links = check(manifest, owner, common.ARM, phase, output)
            closed = arm / (phase + '_closed.json')
            owned.create(closed, {'manifest_sha256': owned.sha(path), 'invocation_id': owner['invocation_id'],
                'arm': common.ARM, 'phase': phase, 'all6_passed': True, 'torchrun_exit_code': 0, 'rank_results': rank_links})
            closures[phase] = link(closed)
        if len({(row['worker_pid'], row['worker_start_ticks'])
                for phase in rows.values() for row in phase.values()}) != 12:
            raise RuntimeError('Update and fresh restore require twelve distinct actual worker epochs')
        exact = common.compare_completed(baseline, {'rows': rows})
        if owned.Ops().cgroup_pids(owner['control_group']) != {owner['main_pid']}:
            raise RuntimeError('All actual builder/update/restore processes must exit before backing release')
        memory = original.actual_memory(owner)
        backing.close(); backing_closed = True
        completion = artifact / 'candidate_cycle_completion_untimed.json'
        owned.create(completion, {'kind': common.KIND, 'status': 'pass',
            'manifest': link(path), 'owner': owner, 'exact_comparison': exact, 'phases': closures,
            'actual_owned_memory_before_backing_release': memory,
            'shared_backing_released_after_all_owned_children_gone': True,
            'production_admission': False, 'input_consumption': False})
        elapsed = (time.monotonic_ns() - started) / 1e9
        B, S = baseline['observed_baseline_arm_elapsed_seconds'], baseline['observed_old_shared_setup_seconds']
        owned.create(artifact / 'candidate_cycle_result.json', {'kind': common.KIND, 'status': 'pass',
            'manifest': link(path), 'owner': owner, 'historical_baseline_access': manifest['historical_baseline_access'],
            'diagnostic_runtime_profile': common.PROFILE, 'exact_comparison': exact, 'phases': closures,
            'completion': link(completion),
            'candidate_complete_elapsed_seconds_including_backing_creation': elapsed,
            'baseline_complete_elapsed_seconds': B, 'original_shared_setup_seconds_charged_each_arm': S,
            'charged_elapsed_fraction': (elapsed + S) / (B + S), 'half_elapsed_verified': elapsed + S <= (B + S) / 2,
            'actual_owned_memory_before_backing_release': memory,
            'shared_backing_creation_charged_to_candidate': True, 'serving_sync_and_rollouts_included': False,
            'shared_backing_release_and_completion_IO_charged_to_candidate': True,
            'production_admission': False, 'input_consumption': False})
    except BaseException:
        import traceback
        owned.create(artifact / 'candidate_cycle_failure.json', {'kind': common.KIND, 'status': 'failure',
            'error': traceback.format_exc(limit=40), 'production_admission': False, 'input_consumption': False})
        raise
    finally:
        if not backing_closed:
            closed = close_owned_children(owner)
            owned.create(artifact / 'candidate_failed_children_closed_v1.json', closed)
            backing.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--id', default='RESUMBASESHARED1')
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--coordinator', action='store_true')
    parser.add_argument('--build-packed', action='store_true'); parser.add_argument('--manifest', type=Path)
    for name in ('packet', 'review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    if args.build_packed:
        build_packed(args.manifest); return
    if args.coordinator:
        coordinator(args.manifest); return
    manifest, payloads = build(args.id)
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_shared_candidate_only_no_runtime', 'manifest': manifest,
            'CUDA_actions': 0, 'actual_half_elapsed_verified': False})); return
    if not all((args.packet, args.packet_sha, args.review, args.review_sha)):
        raise ValueError('Exact combined CPU packet and independent review required')
    manifest['diagnostic_source_packet'] = {'path': str(args.packet.resolve()), 'sha256': args.packet_sha}
    manifest['diagnostic_source_review'] = {'path': str(args.review.resolve()), 'sha256': args.review_sha}
    review_gate(manifest)
    for proof in (manifest['diagnostic_source_packet'], manifest['diagnostic_source_review']):
        manifest['source_sha256'][str(Path(proof['path']).relative_to(ROOT))] = proof['sha256']
    artifact = Path(manifest['resource_request']['artifact_root'])
    resources = original.c.live_preflight(manifest, artifact)
    artifact.mkdir(mode=0o700)
    for path, value in payloads.items():
        if path.name == 'shared_backing_plan_v1.json':
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
            with os.fdopen(fd, 'wb') as stream:
                stream.write(raw(value, sort_keys=False)); stream.flush(); os.fsync(stream.fileno())
        else:
            owned.create(path, value)
    owned.create(artifact / 'manifest.json', manifest)
    owned.create(artifact / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': owned.sha(artifact / 'manifest.json'), 'source_sha256': manifest['source_sha256'],
        'production_admission': False, 'optimizer_admission': False, 'input_consumption': False,
        'diagnostic_optimizer_steps_per_arm': 1, 'no_swap': True, **resources})
    owner = original.c.launch_owned(manifest, artifact, lambda owner: None, allowed=[manifest['coordinator_command']])
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'production_admission': False}), flush=True)


if __name__ == '__main__':
    main()
