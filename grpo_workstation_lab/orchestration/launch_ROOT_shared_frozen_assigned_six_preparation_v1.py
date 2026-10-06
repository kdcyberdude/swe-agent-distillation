"""One ROOT-owned six-writer backing preparation; default dry is stdlib only."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path[:0] = [str(G / 'orchestration'), str(G / 'adapters')]
import launch_context32k13_parent_v1 as c
import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as closure
import shared_frozen_assigned_six_preparation_worker_v1 as leaf

p, lease = c.p, c.lease
IDENT = leaf.IDENT
UNIT = 'grpo-lab-' + IDENT.lower() + '.service'
O = G / 'experiments' / IDENT
READY = G / 'reports/ROOT_shared_frozen_assigned_six_preparation_parent_v1_CPU_preparation.json'
WORKER_READY = G / 'reports/shared_frozen_assigned_six_preparation_worker_v1_CPU_preparation.json'
PREVIOUS = G / 'reports/ROOT_actual_native_CURRENT_connections_outer_MLP_cycle_qualification_v1.json'
UUIDS = ('GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4', 'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
    'GPU-ef79a5da-b848-4f9d-0757-fef2c475b445', 'GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7',
    'GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c', 'GPU-1738707b-dfa6-96df-839a-a291d4272011')
RESOURCE = {'physical_gpu_indices': list(range(6)), 'ports': [], 'cpu_threads': 24,
    'host_ram_peak_gib_estimate': 160, 'host_ram_reserve_gib': 32,
    'per_gpu_peak_vram_gib_estimate': 9, 'per_gpu_peak_vram_gib_estimate_by_index': [9] * 6,
    'per_gpu_reserve_gib': 2, 'timeout_seconds': 3600, 'timeout_stop_seconds': 10,
    'docker_slots': 0, 'disk_output_quota_gib': 2, 'disk_free_min_gib': 32}
ENV = {'QAT_LAB_GPU_LEASE': '1', 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
    'CUDA_VISIBLE_DEVICES': '0,1,2,3,4,5', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4', 'PYTHONDONTWRITEBYTECODE': '1',
    'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8',
    'PYTORCH_ALLOC_CONF': 'backend:cudaMallocAsync', 'PYTORCH_CUDA_ALLOC_CONF': 'backend:cudaMallocAsync',
    'PYTHONPATH': str(R / 'benchmarks/.venv/lib/python3.12/site-packages')}


def stamp():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'time_ns': time.time_ns(),
        'monotonic_ns': time.monotonic_ns()}


def link(path): return {'path': str(path), 'sha256': p.sha(path)}
def checked(ref): return c.checked(Path(ref['path']), ref['sha256'])


def assignments(plan):
    rows = [leaf.assignment(plan, rank) for rank in range(6)]
    names = [name for row in rows for name in row['ranges']]
    c.require(len(names) == len(set(names)) == 890 and set(names) == set(plan['layout'])
        == set(plan['descriptors']), 'Disjoint exhaustive410 dense and480 packed names required')
    for region, length in plan['lengths'].items():
        ranges = sorted((offset, size) for row in rows for r, offset, size in row['ranges'].values() if r == region)
        end = 0
        for offset, size in ranges:
            c.require(offset == end, 'Assigned backing must have no overlaps or gaps')
            end += size
        c.require(end == length, 'Assigned backing extent differs')
    for name, (region, offset, size) in plan['layout'].items():
        d = plan['descriptors'][name]
        c.require(d['dtype'] in ('int32', 'bfloat16') and len(d['shape']) == 2
            and d['stride'] == [d['shape'][1], 1]
            and size == d['shape'][0] * d['shape'][1] * (4 if d['dtype'] == 'int32' else 2),
            'Original contiguous shape/dtype/stride extent required')
    return rows


def original_inputs():
    plan = checked(leaf.PLAN_REF)
    rows = assignments(plan)
    maps = {region: checked(ref)['raw_hashes']['tensor_sha256']
        for region, ref in leaf.EXPECTED_BUILD_RECEIPTS.items()}
    c.require(len(maps['dense']) == 410 and len(maps['packed']) == 480
        and set(maps['dense']) == set(plan['specs'])
        and set(maps['packed']) == set(plan['layout']) - set(plan['specs']),
        'Original410 dense and240 groups/480 q-scale hash references required')
    return plan, rows, {**maps['dense'], **maps['packed']}


def source_gate(manifest):
    packet = checked(manifest['diagnostic_source_packet'])
    peer = checked(manifest['diagnostic_source_review'])
    worker = checked(packet['worker_preparation'])
    c.require(packet['kind'] == 'ROOT_shared_frozen_assigned_six_preparation_parent_v1_CPU_preparation'
        and packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0
        and peer['kind'] == 'shared_frozen_assigned_six_preparation_v1_independent_source_review'
        and peer['status'] == 'pass_CPU_source_scope_only' and peer['independent_review'] is True
        and peer['reviewed_packet'] == manifest['diagnostic_source_packet']
        and peer['source_sha256'] == packet['source_sha256']
        and worker['kind'] == 'shared_frozen_assigned_six_preparation_worker_v1_CPU_preparation'
        and worker['CPU_checks_status'] == 'pass' and worker['GPU_runtime_actions'] == 0
        and manifest['worker_preparation'] == packet['worker_preparation']
        and all(packet['source_sha256'].get(k) == v for k, v in worker['source_sha256'].items()),
        'Exact independent combined preparation review and frozen worker source required')
    for relative, expected in manifest['source_sha256'].items():
        path = (R / relative).resolve()
        c.require(path.is_relative_to(R) and path.suffix in ('.py', '.json', '.md', '.log')
            and ('models' not in path.relative_to(R).parts
                or path == R / 'models/gemma-4-31b-it-qat-w4a16-ct/config.json') and p.sha(path) == expected,
            'Only exact source/small metadata pins admitted: ' + relative)
    c.require(all(manifest['source_sha256'].get(k) == v for k, v in packet['source_sha256'].items()),
        'Combined source closure changed')


def build(peer=None, preceding=None):
    plan, rows, _ = original_inputs()
    entry = ['/usr/bin/python3', str(Path(__file__).resolve()), '--coordinator', '--manifest', str(O / 'manifest.json')]
    sources, packet_ref, worker_ref = {}, None, link(WORKER_READY) if WORKER_READY.is_file() else None
    if READY.is_file():
        packet_ref = link(READY)
        packet = checked(packet_ref)
        c.require(packet['CPU_checks_status'] == 'pass' and packet['GPU_runtime_actions'] == 0,
            'Sealed CPU-only preparation required')
        sources.update(packet['source_sha256'])
        sources[str(READY.relative_to(R))] = packet_ref['sha256']
        c.require(packet['worker_preparation'] == worker_ref, 'Frozen worker packet changed')
    for ref in (leaf.PLAN_REF, *leaf.EXPECTED_BUILD_RECEIPTS.values()):
        sources[str(Path(ref['path']).relative_to(R))] = ref['sha256']
    for path in (Path(__file__).resolve(), Path(leaf.__file__), Path(c.__file__), Path(p.__file__),
            Path(lease.__file__), Path(closure.__file__)):
        sources[str(path.relative_to(R))] = p.sha(path)
    if peer:
        sources[str(Path(peer['path']).relative_to(R))] = peer['sha256']
    manifest = {'kind': 'ROOT_shared_frozen_assigned_six_preparation_manifest_v1', 'id': IDENT, 'unit': UNIT,
        'resource_request': {**RESOURCE, 'artifact_root': str(O), 'gpu_uuids': list(UUIDS)},
        'component_contract': leaf.CONTRACT, 'shared_backing_plan': leaf.PLAN_REF,
        'expected_build_receipts': leaf.EXPECTED_BUILD_RECEIPTS, 'assignments': rows,
        'source_sha256': sources, 'diagnostic_source_packet': packet_ref, 'diagnostic_source_review': peer,
        'worker_preparation': worker_ref,
        'preceding_closed_qualification': preceding, 'coordinator_command': entry,
        'writer_commands': [['/usr/bin/python3', str(Path(leaf.__file__).resolve()), '--execute',
            '--manifest', str(O / 'manifest.json'), '--rank', str(rank)] for rank in range(6)],
        'command': ['env', *(name + '=' + value for name, value in ENV.items()), *entry],
        'production_admission': False, 'input_consumption': False, 'optimizer_steps': 0,
        'GPU6_touched': False, 'training_integration': False, 'capacity_or_gradient_or_speed_qualified': False}
    if peer: source_gate(manifest)
    return manifest, entry


def validate_manifest(manifest, path):
    c.require(Path(path) == O / 'manifest.json' and manifest['id'] == IDENT and manifest['unit'] == UNIT
        and manifest['kind'] == 'ROOT_shared_frozen_assigned_six_preparation_manifest_v1'
        and manifest['resource_request'] == {**RESOURCE, 'artifact_root': str(O), 'gpu_uuids': list(UUIDS)}
        and manifest['component_contract'] == leaf.CONTRACT and manifest['shared_backing_plan'] == leaf.PLAN_REF
        and manifest['expected_build_receipts'] == leaf.EXPECTED_BUILD_RECEIPTS
        and manifest['production_admission'] is False and manifest['input_consumption'] is False
        and manifest['optimizer_steps'] == 0 and manifest['GPU6_touched'] is False
        and manifest['training_integration'] is False, 'Exact isolated standalone resource/scope contract required')
    c.require(all(os.environ.get(key) == value for key, value in ENV.items()), 'Exact pre-Torch owned environment required')
    source_gate(manifest)
    plan, rows, hashes = original_inputs()
    c.require(manifest['assignments'] == rows
        and manifest['coordinator_command'] == ['/usr/bin/python3', str(Path(__file__).resolve()),
            '--coordinator', '--manifest', str(path)]
        and manifest['writer_commands'] == [['/usr/bin/python3', str(Path(leaf.__file__).resolve()),
            '--execute', '--manifest', str(path), '--rank', str(rank)] for rank in range(6)],
        'Actual coordinator/writer commands and complete assigned ranges required')
    return plan, hashes


def wait_file(path):
    deadline = time.monotonic() + 30
    while not path.is_file() and time.monotonic() < deadline: time.sleep(.05)
    c.require(path.is_file(), 'Owned publication deadline exceeded: ' + str(path))


def memory_snapshot(owner):
    directory = Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/')
    row = {key + '_bytes': int((directory / ('memory.' + key)).read_text()) for key in ('current', 'peak', 'max')}
    c.require(row['max_bytes'] == 192 * 2**30 and 0 <= row['current_bytes'] <= row['peak_bytes'] <= 160 * 2**30,
        'Whole owned preparation host160GiB peak/exact192GiB maximum required')
    return row


def owner_gate(manifest, owner, admission, actual, active):
    c.require(owner['unit'] == UNIT and owner['cmdline'] == manifest['coordinator_command']
        and all(actual[key] == owner[key] for key in ('unit', 'main_pid', 'main_start_ticks', 'cmdline', 'control_group', 'invocation_id'))
        and os.environ.get('INVOCATION_ID') == owner['invocation_id']
        and Path('/proc/self/cgroup').read_text().strip() == '0::' + owner['control_group'],
        'Original owner process epoch/argv/cgroup/invocation required')
    c.require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == p.sha(O / 'manifest.json')
        and admission['source_sha256'] == manifest['source_sha256']
        and admission['all_selected_GPUs_released_before_launch'] is True,
        'Exact ROOT parent manifest/source/release admission required')
    rows = [row for row in active if row.get('id') == IDENT]
    c.require(len(rows) == 1 and rows[0]['unit'] == UNIT and rows[0]['main_pid_at_launch'] == str(owner['main_pid'])
        and all(rows[0].get(key) == manifest['resource_request'][key] for key in ('gpu_uuids', 'ports',
            'cpu_threads', 'host_ram_peak_gib_estimate', 'host_ram_reserve_gib', 'docker_slots', 'timeout_seconds')),
        'Exact original parent active resource lease required')


def runtime_owner(manifest):
    wait_file(O / 'parent_owned_v1.json')
    owner = c.load(O / 'parent_owned_v1.json')
    ops = p.Ops()
    actual = p.identity(ops, UNIT, [manifest['coordinator_command']], invocation=owner['invocation_id'])
    owner_gate(manifest, owner, c.load(O / 'parent_admission_v1.json'), actual, c.load(lease.STATE)['active_lab_jobs'])
    result = ops.run(['systemctl', '--user', 'show', UNIT, '-p', 'MemoryMax', '-p', 'MemorySwapMax',
        '-p', 'CPUQuotaPerSecUSec', '-p', 'RuntimeMaxUSec', '-p', 'TimeoutStopUSec', '-p', 'KillMode', '-p', 'Restart'], timeout=8)
    fields = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    c.require(result.returncode == 0 and fields['MemoryMax'] == str(192 * 2**30) and fields['MemorySwapMax'] == '0'
        and duration_us(fields['CPUQuotaPerSecUSec']) == 24 * 1000000
        and duration_us(fields['RuntimeMaxUSec']) == 3600 * 1000000
        and duration_us(fields['TimeoutStopUSec']) == 10 * 1000000
        and fields['KillMode'] == 'control-group' and fields['Restart'] == 'no',
        'Actual exact bounded systemd preparation scope required')
    memory_snapshot(owner)
    return owner


def writer_gate(path, rank):
    c.require('torch' not in sys.modules and type(rank) is int and rank in range(6),
        'Valid physical rank and fresh pre-Torch process required')
    path = Path(path).resolve(); manifest = c.load(path)
    plan, hashes = validate_manifest(manifest, path)
    owner = runtime_owner(manifest)
    started = O / f'writer-started-rank-{rank}.json'; wait_file(started)
    writer = c.load(started); ops = p.Ops()
    c.require(writer['rank'] == rank and writer['pid'] == os.getpid()
        and writer['start_ticks'] == ops.start_ticks(os.getpid())
        and writer['cmdline'] == manifest['writer_commands'][rank] == p.command_line(os.getpid())
        and writer['invocation_id'] == owner['invocation_id'] and writer['control_group'] == owner['control_group']
        and writer['manifest_sha256'] == p.sha(path), 'Exact six assigned writer epoch/argv/owner/source required')
    fds = c.load(O / 'shared_backing_creator_fds_v1.json')
    c.require(fds['owner'] == owner and fds['manifest_sha256'] == p.sha(path)
        and set(fds['fd_links']) == {'dense', 'packed'}, 'Actual two original owner-held backing descriptors required')
    for region, ref in fds['fd_links'].items():
        fd_path = Path(ref['path'])
        c.require(fd_path.parent == Path('/proc') / str(owner['main_pid']) / 'fd' and fd_path.name.isdecimal(),
            'Only original owner descriptor paths admitted')
        fd = os.open(fd_path, os.O_RDONLY | os.O_CLOEXEC)
        try:
            info = os.fstat(fd)
            c.require([info.st_dev, info.st_ino, info.st_size] == ref['fstat']
                and info.st_size == plan['lengths'][region] and fcntl.fcntl(fd, fcntl.F_GET_SEALS) & 9 == 0,
                'Exact unsealed writer backing identity/extent required before Torch')
        finally: os.close(fd)
    selected = manifest['assignments'][rank]
    return {'manifest': manifest, 'owner': owner, 'plan': plan, 'fd_links': fds['fd_links'],
        'writer': writer, 'assignment': selected, 'expected_hashes': {name: hashes[name] for name in selected['ranges']}}


# Reuse the existing exact-cgroup/pidfd cleanup body without importing its training module.
_cleanup_source = G / 'orchestration/launch_BASE_shared_host_cycle_parent_v1.py'
c.require(p.sha(_cleanup_source) == '3d1127783f760bf7ff938389f8e3cc2aca6fa00fc9a7cc48824cb601a2f95611',
    'Preserved exact owned-child cleanup source changed')
_cleanup_tree = ast.parse(_cleanup_source.read_text())
_cleanup_tree.body = [node for node in _cleanup_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'close_owned_children']
c.require(len(_cleanup_tree.body) == 1, 'One unchanged original owned-child cleanup body required')
owned = p
exec(compile(ast.fix_missing_locations(_cleanup_tree), str(_cleanup_source), 'exec'), globals())
_duration_source = G / 'adapters/qat_bf16_context32k_backward_v5.py'
_duration_tree = ast.parse(_duration_source.read_text())
_duration_tree.body = [node for node in _duration_tree.body if isinstance(node, ast.FunctionDef) and node.name == 'duration_us']
c.require(len(_duration_tree.body) == 1, 'One original systemd duration parser required')
exec(compile(ast.fix_missing_locations(_duration_tree), str(_duration_source), 'exec'), globals())


def card_sample():
    result = p.Ops().run(['nvidia-smi', '-i', '0,1,2,3,4,5', '--query-gpu=index,uuid,memory.used',
        '--format=csv,noheader,nounits'], timeout=8)
    c.require(result.returncode == 0, 'Owned-card memory sample unavailable')
    rows = {}
    for line in result.stdout.splitlines():
        index, uuid, mib = [part.strip() for part in line.split(',')]
        rank = int(index); used = int(mib) * 2**20
        c.require(rank in range(6) and uuid == UUIDS[rank] and rank not in rows and used <= 9 * 2**30,
            'Actual own-card sample exceeds diagnostic9GiB cap or identity differs')
        rows[rank] = used
    c.require(set(rows) == set(range(6)), 'All six own-card memory samples required')
    return rows


def require_writer_rows(manifest, owner, plan, rows, hashes):
    c.require(len(rows) == 6, 'Exactly six successful writer receipts required')
    combined = {}
    for rank, row in enumerate(rows):
        selected = manifest['assignments'][rank]
        expected_writer = c.load(O / f'writer-started-rank-{rank}.json')
        c.require(row['kind'] == 'shared_frozen_assigned_six_writer_result_v1' and row['status'] == 'pass'
            and row['rank'] == row['physical_index'] == rank and row['GPU_uuid'] == UUIDS[rank]
            and row['actual_GPU']['uuid'] == UUIDS[rank] and row['writer'] == expected_writer
            and row['owner'] == owner and row['manifest_sha256'] == p.sha(O / 'manifest.json')
            and row['plan'] == leaf.PLAN_REF and row['source_sha256'] == manifest['source_sha256']
            and row['assigned_layers'] == selected['layers'] and row['assigned_ranges'] == selected['ranges']
            and row['descriptors'] == {name: plan['descriptors'][name] for name in selected['ranges']}
            and all(row[key] is True for key in ('original_bytes_equal', 'writable_aliases_released', 'mappings_closed', 'caches_empty'))
            and row['optimizer_steps'] == 0 and row['allocator_backend'] == 'cudaMallocAsync'
            and row['CUDA_connection_environment_before_Torch'] == {'CUDA_DEVICE_MAX_CONNECTIONS': '8', 'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
            and 0 <= row['torch_peak_allocated_device_bytes'] <= row['torch_peak_reserved_device_bytes'] <= 8 * 2**30,
            'Exact successful original-byte writer/assignment/descriptor/lifetime/cap receipt required')
        c.require(row['both_branches_joined'] is True
            and row['preparation_schedule'] == 'CPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings',
            'Both original separately mapped dense/packed branches must join before creator release')
        clocks = row['clocks']
        c.require(clocks['overall_start']['monotonic_ns'] <= min(clocks['dense_start']['monotonic_ns'], clocks['packed_start']['monotonic_ns'])
            and clocks['dense_start']['monotonic_ns'] <= clocks['dense_end']['monotonic_ns']
            and clocks['packed_start']['monotonic_ns'] <= clocks['packed_end']['monotonic_ns']
            and max(clocks['dense_end']['monotonic_ns'], clocks['packed_end']['monotonic_ns']) <= clocks['closed']['monotonic_ns']
            <= clocks['overall_end']['monotonic_ns'], 'Exact labeled branch/join/close clocks required')
        leaf.require_complete(selected, row['dense_tensor_sha256'], row['packed_tensor_sha256'],
            {name: hashes[name] for name in selected['ranges']})
        c.require(p.Ops().start_ticks(expected_writer['pid']) != expected_writer['start_ticks'],
            'Every exact successful writer must exit before seal')
        combined.update(row['dense_tensor_sha256']); combined.update(row['packed_tensor_sha256'])
    c.require(combined == hashes, 'All410 dense and480 packed hashes must match original full build')


def wait_writers(processes, owner):
    deadline = time.monotonic() + RESOURCE['timeout_seconds'] - 90
    samples = []
    while True:
        codes = [process.poll() for process in processes]
        c.require(not any(code not in (None, 0) for code in codes), 'Assigned writer failed; no seals or success publication')
        samples.append({'clock': stamp(), 'card_used_bytes': card_sample(), 'owned_host': memory_snapshot(owner)})
        if all(code == 0 for code in codes): return samples
        c.require(time.monotonic() < deadline, 'Bounded assigned writers deadline exceeded')
        time.sleep(1)


def sealed_hashes(backing, plan):
    result = {}
    for name in plan['layout']:
        view = backing.readonly_view(name)
        try: result[name] = hashlib.sha256(view).hexdigest()
        finally: view.release(); del view
    return result


def coordinator(path):
    start = stamp(); manifest = c.load(path)
    plan, hashes = validate_manifest(manifest, Path(path)); owner = runtime_owner(manifest)
    c.require(owner['main_pid'] == os.getpid(), 'Original MainPID must retain both backings')
    from shared_frozen_memfd_backing_v2 import FrozenMemfdBacking
    backing = FrozenMemfdBacking(plan['lengths'], plan['layout']); closed = False
    try:
        fd_links = {}
        for region in ('dense', 'packed'):
            fd = backing.fileno(region); info = os.fstat(fd)
            fd_links[region] = {'path': f'/proc/{os.getpid()}/fd/{fd}', 'fstat': [info.st_dev, info.st_ino, info.st_size]}
        p.create(O / 'shared_backing_creator_fds_v1.json', {'owner': owner, 'manifest_sha256': p.sha(path), 'fd_links': fd_links})
        processes = []
        for rank, command in enumerate(manifest['writer_commands']):
            process = subprocess.Popen(command, env=dict(os.environ)); processes.append(process)
            deadline = time.monotonic() + 5
            while p.command_line(process.pid) != command and time.monotonic() < deadline: time.sleep(.01)
            c.require(p.command_line(process.pid) == command, 'Actual assigned writer command differs')
            p.create(O / f'writer-started-rank-{rank}.json', {'rank': rank, 'pid': process.pid,
                'start_ticks': p.Ops().start_ticks(process.pid), 'cmdline': command,
                'invocation_id': owner['invocation_id'], 'control_group': owner['control_group'], 'manifest_sha256': p.sha(path)})
        writer_start = stamp(); samples = wait_writers(processes, owner)
        rows = [c.load(O / f'rank-{rank}.json') for rank in range(6)]
        require_writer_rows(manifest, owner, plan, rows, hashes)
        c.require(p.Ops().cgroup_pids(owner['control_group']) == {owner['main_pid']}, 'All writable creator children must exit before sealing')
        joined = stamp(); backing.seal()
        c.require(all(fcntl.fcntl(backing.fileno(region), fcntl.F_GET_SEALS) & 15 == 15 for region in ('dense', 'packed')),
            'All four seals on both original backings required')
        sealed = stamp(); actual_hashes = sealed_hashes(backing, plan)
        c.require(actual_hashes == hashes, 'Sealed full backing bytes differ from original410+480 tensors')
        verified = stamp(); host = memory_snapshot(owner)
        backing.close(); closed = True
        released = stamp()
        p.create(O / 'result.json', {'kind': 'shared_frozen_assigned_six_preparation_result_v1', 'status': 'pass',
            'manifest': link(path), 'owner': owner, 'source_sha256': manifest['source_sha256'], 'plan': leaf.PLAN_REF,
            'ranks': [link(O / f'rank-{rank}.json') for rank in range(6)], 'expected_build_receipts': leaf.EXPECTED_BUILD_RECEIPTS,
            'all410_dense_and480_packed_original_hashes_exact': True, 'original_shapes_dtypes_strides_exact': True,
            'all_writer_epochs_gone': True, 'all_writable_aliases_released_before_seal': True, 'all_four_seals': True,
            'all_parent_readers_and_FDs_released': True, 'no_training_readers': True,
            'raw_tensor_sha256': actual_hashes, 'clock': {'overall_start': start, 'writers_launched': writer_start,
                'writers_joined': joined, 'both_backings_sealed': sealed, 'sealed_bytes_verified': verified, 'backings_released': released},
            'preparation_elapsed_seconds': (released['monotonic_ns'] - start['monotonic_ns']) / 1e9,
            'owned_host_memory': host, 'card_memory_samples': samples, 'sampled_not_continuous_card_peak': True,
            'optimizer_steps': 0, 'GPU6_touched': False, 'training_integration': False,
            'capacity_or_gradient_or_speed_qualified': False})
    except BaseException:
        import traceback
        p.create(O / 'preparation_failed_v1.json', {'status': 'failed', 'error': traceback.format_exc(), 'clock': stamp(),
            'training_integration': False, 'success_or_seal_qualified': False})
        raise
    finally:
        if not closed:
            p.create(O / 'failed_writer_cleanup_v1.json', close_owned_children(owner))
            backing.close()


def preceding_gate(ref):
    c.require(ref is not None and Path(ref['path']) == PREVIOUS, 'Exact preceding full mixed qualifier required before live admission')
    prior = checked(ref)
    c.require(prior['status'] == 'pass' and prior['actual_CURRENT_P4_group5_cycle_correctness_qualified'] is True,
        'Preceding actual full mixed cycle must pass')
    complete = checked(prior['inputs']['candidate']['arm_complete'])
    c.require(complete['kind'] == 'ROOT_actual_CURRENT_matched_arm_complete_v1' and complete['status'] == 'pass'
        and complete['all_GPU_phases_complete'] is True, 'Original update and fresh must naturally complete')
    for name in ('update_closure', 'fresh_closure'):
        row = checked(complete[name])
        c.require(row['status'] == 'pass' and row['ended_lease']['ended'] is True,
            'Both exact previous phase leases must be closed')
    return prior


def execute(manifest, entry, start):
    preceding_gate(manifest['preceding_closed_qualification']); source_gate(manifest)
    resources = c.live_preflight(manifest, O)
    O.mkdir(mode=0o700); p.create(O / 'manifest.json', manifest)
    p.create(O / 'parent_admission_v1.json', {'root_authorized_once': True, 'manifest_sha256': p.sha(O / 'manifest.json'),
        'source_sha256': manifest['source_sha256'], 'all_selected_GPUs_released_before_launch': True,
        'preceding_closed_qualification': manifest['preceding_closed_qualification'], 'resources': resources, 'start': start})
    owner = c.launch_owned(manifest, O, lambda owner: None, allowed=[entry]); ops = p.Ops()
    while ops.show(UNIT)['ActiveState'] in ('active', 'activating', 'deactivating'): time.sleep(2)
    terminal = p.terminal_owned(ops, owner)
    outcome = ops.run(['systemctl', '--user', 'show', UNIT, '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    fields = dict(line.split('=', 1) for line in outcome.stdout.splitlines() if '=' in line)
    apps = ops.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], timeout=8)
    c.require(outcome.returncode == apps.returncode == 0 and all(line.split(',')[0].strip() not in UUIDS
        for line in apps.stdout.splitlines() if line.strip()), 'Owned preparation CUDA contexts must be gone')
    p.create(O / 'root_actual_natural_terminal_v1.json', {'owner': owner, 'terminal': terminal,
        'outcome': fields, 'selected_GPU_contexts_gone': True, **stamp()})
    with lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, retired = closure.retire_exact_lease(c.load(lease.STATE), O, owner, link(O / 'root_actual_natural_terminal_v1.json'), stamp()['UTC'])
        lease.atomic_json(lease.STATE, state)
    passed = terminal['state'] == 'inactive' and fields == {'Result': 'success', 'ExecMainStatus': '0'}
    if not passed:
        p.create(O / 'root_actual_failed_component_closed_v1.json', {'status': 'failed',
            'owner': link(O / 'parent_owned_v1.json'), 'manifest': link(O / 'manifest.json'),
            'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
            'automatic_retry': False, 'GPU6_touched': False, **stamp()})
    c.require(passed, 'Assigned prep failed; exact terminal/lease preserved, no automatic retry')
    result = c.load(O / 'result.json')
    c.require(result['status'] == 'pass' and result['owner'] == owner and result['manifest'] == link(O / 'manifest.json')
        and all(result[key] is True for key in ('all410_dense_and480_packed_original_hashes_exact',
            'original_shapes_dtypes_strides_exact', 'all_writer_epochs_gone', 'all_writable_aliases_released_before_seal',
            'all_four_seals', 'all_parent_readers_and_FDs_released', 'no_training_readers')),
        'Exact successfully sealed/released standalone result required')
    p.create(O / 'root_actual_component_closed_v1.json', {'status': 'pass', 'owner': link(O / 'parent_owned_v1.json'),
        'manifest': link(O / 'manifest.json'), 'terminal': link(O / 'root_actual_natural_terminal_v1.json'), 'lease': retired,
        'results': link(O / 'result.json'), 'ranks': [link(O / f'rank-{rank}.json') for rank in range(6)],
        'fully_charged_controller_elapsed_seconds': (time.monotonic_ns() - start['monotonic_ns']) / 1e9,
        'GPU6_touched': False, 'training_integration': False, **stamp()})
    print(json.dumps({'event': 'standalone_assigned_preparation_closed', 'receipt': link(O / 'root_actual_component_closed_v1.json')}))


def main():
    start = stamp()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--coordinator', action='store_true')
    parser.add_argument('--manifest', type=Path); parser.add_argument('--preparation-sha')
    parser.add_argument('--review', type=Path); parser.add_argument('--review-sha'); parser.add_argument('--preceding-qualification-sha')
    args = parser.parse_args()
    if args.coordinator:
        c.require(args.manifest is not None and not args.execute, 'Exact owned coordinator entry required')
        coordinator(args.manifest); return
    c.require(not args.execute or all((args.preparation_sha, args.review, args.review_sha, args.preceding_qualification_sha)),
        'Exact sealed source/review/preceding qualifier required before execution')
    if args.execute: c.checked(READY, args.preparation_sha)
    manifest, entry = build({'path': str(args.review.resolve()), 'sha256': args.review_sha} if args.review else None,
        {'path': str(PREVIOUS), 'sha256': args.preceding_qualification_sha} if args.preceding_qualification_sha else None)
    if args.execute: execute(manifest, entry, start)
    else: print(json.dumps({'status': 'CPU_dry_only', 'manifest': manifest, 'Torch_imported': 'torch' in sys.modules,
        'launch_admitted': False, 'GPU_runtime_actions': 0}))


if __name__ == '__main__': main()
