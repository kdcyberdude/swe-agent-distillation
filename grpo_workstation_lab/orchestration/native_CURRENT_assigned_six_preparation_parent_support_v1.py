"""Truthful six-creator startup for the controlled CURRENT candidate only."""
from contextlib import contextmanager
import copy
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time
from types import FunctionType

import launch_ROOT_shared_frozen_assigned_six_preparation_v1 as component

c, p, leaf, R, G = component.c, component.p, component.leaf, component.R, component.G
IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'
UNIT = 'grpo-lab-' + IDENT.lower() + '.service'
O = G / 'experiments' / IDENT
ENTRY = G / 'adapters/native_CURRENT_assigned_six_preparation_update_v1.py'
PACKET = G / 'reports/native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation.json'
COMPONENT_CLOSED = G / 'experiments/SHAREDFROZENASSIGNEDSIXPREP1/root_actual_component_closed_v1.json'
WRITER_KIND = 'shared_frozen_assigned_six_training_writer_result_v1'
REVIEW_KIND = 'native_CURRENT_assigned_six_preparation_v1_independent_source_review'
FULL_RESOURCE = {'physical_gpu_indices': list(range(6)), 'ports': [29855], 'cpu_threads': 24,
    'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
    'per_gpu_peak_vram_gib_estimate_by_index': [27, 27, 23, 23, 23, 27], 'per_gpu_reserve_gib': .4,
    'timeout_seconds': 10800, 'timeout_stop_seconds': 90, 'docker_slots': 0,
    'disk_output_quota_gib': 8, 'disk_free_min_gib': 100}


def _bind(function, namespace, constants=None):
    code = function.__code__
    if constants:
        code = code.replace(co_consts=tuple(constants.get(value, value) if isinstance(value, str) else value
            for value in code.co_consts))
    bound = FunctionType(code, namespace, function.__name__, function.__defaults__, function.__closure__)
    bound.__kwdefaults__ = function.__kwdefaults__
    return bound


def _source_pins(packet):
    # Old898 includes historical payload references. Only new source and the
    # unchanged standalone69 code/small metadata map are opened here.
    original = c.checked(component.READY, 'beaca18cc63ab4259838d21fbea270b9a5d66090e44c496a59408e8e7bbfdfe7')
    pins = dict(original['source_sha256'])
    for name, digest in packet['new_source_sha256'].items():
        c.require(name not in pins or pins[name] == digest, 'New startup source conflicts with frozen component')
        pins[name] = digest
    c.require(all(packet['source_sha256'].get(name) == digest for name, digest in pins.items()),
        'Full startup packet must preserve unchanged component69 source pins')
    for name, digest in pins.items():
        path = (R / name).resolve()
        c.require(path.is_relative_to(R) and path.suffix in ('.py', '.json', '.md', '.log')
            and ('models' not in path.relative_to(R).parts
                or path == R / 'models/gemma-4-31b-it-qat-w4a16-ct/config.json') and p.sha(path) == digest,
            'Only exact new/component source and small metadata may be checked')
    return pins


def assigned_preparation_gate(manifest):
    spec = manifest['assigned_preparation']
    c.require(set(spec) == {'kind', 'standalone_component', 'preceding_full_cycle_qualification',
        'source_packet', 'independent_review'} and spec['kind'] == 'native_CURRENT_assigned_six_preparation_v1'
        and spec['source_packet']['path'] == str(PACKET)
        and spec['standalone_component']['path'] == str(COMPONENT_CLOSED), 'Exact new assigned startup descriptor required')
    packet, review = component.checked(spec['source_packet']), component.checked(spec['independent_review'])
    c.require(packet['kind'] == 'native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation'
        and packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False and packet['GPU_runtime_actions'] == 0
        and review['kind'] == REVIEW_KIND and review['status'] == 'pass_CPU_source_scope_only'
        and review['independent_review'] is True and review['reviewed_packet'] == spec['source_packet']
        and review['source_sha256'] == packet['source_sha256'], 'Exact independent startup integration source review required')
    pins = _source_pins(packet)
    closed = component.checked(spec['standalone_component'])
    c.require(closed['status'] == 'pass' and closed['lease']['ended'] is True and closed['GPU6_touched'] is False,
        'Actual standalone byte-proof component and exact ended lease required')
    old_manifest, owner, terminal, result = (component.checked(closed[key]) for key in ('manifest', 'owner', 'terminal', 'results'))
    c.require(old_manifest['id'] == component.IDENT and old_manifest['source_sha256'] == result['source_sha256']
        and result['kind'] == 'shared_frozen_assigned_six_preparation_result_v1' and result['status'] == 'pass'
        and result['manifest'] == closed['manifest'] and result['owner'] == owner and terminal['owner'] == owner
        and terminal['terminal']['state'] == 'inactive' and terminal['outcome'] == {'Result': 'success', 'ExecMainStatus': '0'}
        and terminal['selected_GPU_contexts_gone'] is True and closed['lease']['id'] == component.IDENT
        and closed['lease']['unit'] == owner['unit'] and closed['lease']['main_pid_at_launch'] == str(owner['main_pid'])
        and closed['lease']['terminal_proof'] == closed['terminal']['path']
        and closed['lease']['terminal_proof_sha256'] == closed['terminal']['sha256'],
        'Exact naturally closed original component owner/result/source/lease required')
    plan, _, hashes = component.original_inputs()
    c.require(result['raw_tensor_sha256'] == hashes and all(result[key] is True for key in
        ('all410_dense_and480_packed_original_hashes_exact', 'original_shapes_dtypes_strides_exact',
         'all_writer_epochs_gone', 'all_writable_aliases_released_before_seal', 'all_four_seals',
         'all_parent_readers_and_FDs_released', 'no_training_readers'))
        and len(closed['ranks']) == 6 and result['ranks'] == closed['ranks'], 'Actual complete sealed890 byte proof required')
    for rank, ref in enumerate(closed['ranks']):
        row = component.checked(ref); selected = leaf.assignment(plan, rank)
        c.require(row['status'] == 'pass' and row['rank'] == row['physical_index'] == rank
            and row['GPU_uuid'] == component.UUIDS[rank] and row['owner'] == owner
            and row['manifest_sha256'] == closed['manifest']['sha256'] and row['source_sha256'] == old_manifest['source_sha256']
            and row['assigned_ranges'] == selected['ranges'] and row['both_branches_joined'] is True
            and row['writable_aliases_released'] is row['mappings_closed'] is row['original_bytes_equal'] is True
            and 0 <= row['torch_peak_allocated_device_bytes'] <= row['torch_peak_reserved_device_bytes'] <= 8 * 2**30,
            'Actual all6 assigned original-byte/closed/capped worker proof required')
        leaf.require_complete(selected, row['dense_tensor_sha256'], row['packed_tensor_sha256'],
            {name: hashes[name] for name in selected['ranges']})
    component.preceding_gate(spec['preceding_full_cycle_qualification'])
    for ref in (spec['source_packet'], spec['independent_review'], spec['standalone_component'],
            spec['preceding_full_cycle_qualification']):
        pins[str(Path(ref['path']).relative_to(R))] = ref['sha256']
    return {'source_sha256': pins, 'descriptor': copy.deepcopy(spec), 'POSTSEAL_single_parent_hash_authorized': True}


def _validate_manifest(manifest, path, *, writer=False):
    c.require(Path(path) == O / 'manifest.json' and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['controlled_arm'] == 'candidate' and manifest['production_admission'] is False
        and manifest['campaign_counter_mutations'] == manifest['new_rollouts'] == 0
        and manifest['resource_request'] == {**FULL_RESOURCE, 'artifact_root': str(O), 'gpu_uuids': list(component.UUIDS)}
        and manifest['shared_backing_plan'] == leaf.PLAN_REF
        and manifest['assigned_preparation_expected_build_receipts'] == leaf.EXPECTED_BUILD_RECEIPTS,
        'Exact new controlled full-training owner/resources and original immutable preparation required')
    pins = assigned_preparation_gate(manifest)['source_sha256']
    c.require(all(manifest['source_sha256'].get(name) == digest for name, digest in pins.items()),
        'Full manifest must pin every new startup source/proof')
    plan, rows, hashes = component.original_inputs()
    c.require(manifest['assigned_preparation_assignments'] == rows and manifest['assigned_preparation_writer_commands']
        == [['/usr/bin/python3', str(ENTRY), '--assigned-writer', '--execute', '--manifest', str(path), '--rank', str(rank)] for rank in range(6)],
        'Exact disjoint full-plan assigned writer commands required')
    expected_environment = {key: value for key, value in component.ENV.items() if key != 'PYTHONPATH'}
    if not writer: expected_environment.update(OMP_NUM_THREADS='2', MKL_NUM_THREADS='2')
    c.require(all(os.environ.get(key) == value for key, value in expected_environment.items()),
        'Original agreed fresh pre-Torch preparation environment required')
    return plan, hashes


def _runtime_owner(manifest):
    component.wait_file(O / 'parent_owned_v1.json'); owner = c.load(O / 'parent_owned_v1.json'); ops = p.Ops()
    actual = p.identity(ops, UNIT, [manifest['coordinator_command']], invocation=owner['invocation_id'])
    _owner_gate(manifest, owner, c.load(O / 'parent_admission_v1.json'), actual, c.load(component.lease.STATE)['active_lab_jobs'])
    props = ops.run(['systemctl', '--user', 'show', UNIT, '-p', 'MemoryMax', '-p', 'MemorySwapMax', '-p', 'CPUQuotaPerSecUSec',
        '-p', 'RuntimeMaxUSec', '-p', 'TimeoutStopUSec', '-p', 'KillMode', '-p', 'Restart'], timeout=8)
    fields = dict(line.split('=', 1) for line in props.stdout.splitlines() if '=' in line)
    c.require(props.returncode == 0 and fields['MemoryMax'] == str(192 * 2**30) and fields['MemorySwapMax'] == '0'
        and component.duration_us(fields['CPUQuotaPerSecUSec']) == 24 * 1000000
        and component.duration_us(fields['RuntimeMaxUSec']) == 10800 * 1000000
        and component.duration_us(fields['TimeoutStopUSec']) == 90 * 1000000
        and fields['KillMode'] == 'control-group' and fields['Restart'] == 'no', 'Original full-training bounded owner scope required')
    component.memory_snapshot(owner)
    return owner


_gate_namespace = dict(vars(component), IDENT=IDENT, UNIT=UNIT, O=O)
_owner_gate = _bind(component.owner_gate, _gate_namespace)
_gate_namespace.update(validate_manifest=lambda manifest, path: _validate_manifest(manifest, path, writer=True), runtime_owner=_runtime_owner)
_writer_gate_original = _bind(component.writer_gate, _gate_namespace,
    {'writer_commands': 'assigned_preparation_writer_commands', 'assignments': 'assigned_preparation_assignments'})


def writer_gate(path, rank):
    # Private function constants bind the actual new fields; saved full records
    # and the fixed standalone gate remain unchanged.
    return _writer_gate_original(path, rank)


def run_writer(path, rank):
    namespace = dict(vars(leaf), execution_gate=writer_gate)
    function = _bind(leaf.worker, namespace, {'shared_frozen_assigned_six_writer_result_v1': WRITER_KIND})
    return function(path, rank)


def _require_rows(manifest, owner, plan, rows, hashes):
    namespace = dict(_gate_namespace)
    function = _bind(component.require_writer_rows, namespace,
        {'shared_frozen_assigned_six_writer_result_v1': WRITER_KIND, 'assignments': 'assigned_preparation_assignments'})
    return function(manifest, owner, plan, rows, hashes)


@contextmanager
def prepared_backing(manifest, owner):
    start = component.stamp(); plan, hashes = _validate_manifest(manifest, O / 'manifest.json')
    c.require(owner == _runtime_owner(manifest) and owner['main_pid'] == os.getpid(), 'Actual released MainPID must retain shared backing')
    from shared_frozen_memfd_backing_v2 import FrozenMemfdBacking
    backing = FrozenMemfdBacking(plan['lengths'], plan['layout'])
    try:
        links = {}
        for region in ('dense', 'packed'):
            fd = backing.fileno(region); info = os.fstat(fd)
            links[region] = {'path': f'/proc/{os.getpid()}/fd/{fd}', 'fstat': [info.st_dev, info.st_ino, info.st_size]}
        p.create(O / 'shared_backing_creator_fds_v1.json', {'owner': owner, 'manifest_sha256': p.sha(O / 'manifest.json'), 'fd_links': links})
        processes = []
        for rank, command in enumerate(manifest['assigned_preparation_writer_commands']):
            process = subprocess.Popen(command, env={**os.environ, 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4'}); processes.append(process)
            deadline = time.monotonic() + 5
            while p.command_line(process.pid) != command and time.monotonic() < deadline: time.sleep(.01)
            c.require(p.command_line(process.pid) == command, 'Exact new assigned writer command required')
            p.create(O / f'writer-started-rank-{rank}.json', {'rank': rank, 'pid': process.pid,
                'start_ticks': p.Ops().start_ticks(process.pid), 'cmdline': command, 'invocation_id': owner['invocation_id'],
                'control_group': owner['control_group'], 'manifest_sha256': p.sha(O / 'manifest.json')})
        samples = component.wait_writers(processes, owner)
        rows = [c.load(O / f'rank-{rank}.json') for rank in range(6)]
        _require_rows(manifest, owner, plan, rows, hashes)
        c.require(p.Ops().cgroup_pids(owner['control_group']) == {owner['main_pid']}, 'All writable writer epochs must exit before seal')
        backing.seal()
        c.require(all(fcntl.fcntl(backing.fileno(region), fcntl.F_GET_SEALS) & 15 == 15 for region in ('dense', 'packed')),
            'Both original backings must receive every seal before READY')
        c.require(component.sealed_hashes(backing, plan) == hashes, 'Post-seal every890 tensor bytes must match original builds')
        common = {'source_sha256': manifest['source_sha256'], 'owner': owner, 'manifest_sha256': p.sha(O / 'manifest.json'),
            'plan': leaf.PLAN_REF, 'fd_links': links, 'all_four_seals': True,
            'writers': [component.link(O / f'rank-{rank}.json') for rank in range(6)]}
        post = O / 'assigned_six_post_seal_v1.json'
        p.create(O / 'assigned_six_preparation_cost_v1.json', {'kind': 'native_CURRENT_assigned_six_preparation_cost_v1',
            'owner': owner, 'manifest_sha256': p.sha(O / 'manifest.json'),
            'card_memory_samples': samples, 'sampled_not_continuous_card_peak': True,
            'owned_host_memory': component.memory_snapshot(owner), 'start': start, 'sealed_hash_complete': component.stamp()})
        p.create(post, {**common, 'kind': 'shared_frozen_assigned_six_POSTSEAL_v1', 'expected_build_receipts': leaf.EXPECTED_BUILD_RECEIPTS,
            'tensor_sha256': hashes, 'descriptors': plan['descriptors'], 'all_writers_exited': True, 'post_seal_hashes_exact': True})
        ready = Path(manifest['shared_backing_ready_path'])
        c.require(ready == O / 'assigned_six_READY_v1.json', 'Only new truthful aggregate READY publication admitted')
        p.create(ready, {**common, 'kind': 'shared_frozen_assigned_six_READY_v1', 'post_seal': component.link(post)})
        yield
    finally:
        cleanup = component.close_owned_children(owner)
        c.require(cleanup['owned_children_gone'], 'Every original training/export reader must exit before backing release')
        backing.close()
        p.create(O / 'shared_backing_released_after_update_v1.json', {'owner': owner, 'owned_children_gone': True,
            'fresh_profile': manifest['fresh_execution_profile'], 'assigned_preparation': manifest['assigned_preparation'],
            'all_parent_readers_and_FDs_released': True, 'end': component.stamp()})
