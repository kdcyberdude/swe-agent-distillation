"""Standalone assigned creator; default CPU dry, no Torch or actions on import.

The parent owns both memfds and seals only after all six writers have exited.
This component preserves the original CPU decompressor and native repack code.
"""
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import importlib
import inspect
import json
import mmap
import os
from pathlib import Path
import sys
import threading
import time
import traceback
import weakref

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
IDENT = 'SHAREDFROZENASSIGNEDSIXPREP1'
GATE_MODULE = 'launch_ROOT_shared_frozen_assigned_six_preparation_v1'
PROVIDER_SHA = '96347815ebdc5da04998b9b83f03294474b1ee481d8e9ad672b3fcf5c2eaa0e7'
PLAN_REF = {'path': str(LAB / 'experiments/RESUMBASESHAREDMLPSTREAM1/shared_backing_plan_v1.json'),
    'sha256': '9006c97cc7f633ef685f821d7c7eb9ab8f90e24a280e9b57bd453b4ff6b333be'}
EXPECTED_BUILD_RECEIPTS = {
    'dense': {'path': str(LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTOUTERMLP1/shared_dense_build_v1.json'),
        'sha256': 'cceac0195fe947ac9b8dfff6e5afc0c230ed7e939c76a49be8cd2cac17091eab'},
    'packed': {'path': str(LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTOUTERMLP1/shared_packed_build_v1.json'),
        'sha256': 'ab93abe0312fe3aaad03a03caeee593e950f921126eb76afeb78e06343414eb3'}}
CONTRACT = {'kind': 'shared_frozen_assigned_six_preparation_component_v1', 'id': IDENT,
    'dense_count': 410, 'packed_group_count': 240, 'packed_groups_per_writer': 40,
    'layers_per_writer': 10, 'CPU_threads_per_writer': 4, 'optimizer_steps': 0,
    'same_two_parent_owned_memfds': True, 'training_integration': False,
    'TORCH_peak_limit_bytes': 8 * 2**30, 'GPU_free_reserve_bytes': 2 * 2**30}


def require(value, message):
    if not value: raise ValueError(message)


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2**20), b''): value.update(chunk)
    return value.hexdigest()


def clock():
    return {'UTC': datetime.now(timezone.utc).isoformat(), 'monotonic_ns': time.monotonic_ns()}


def assignment(plan, rank):
    require(type(rank) is int and rank in range(6), 'One exact physical rank0..5 required')
    require(len(plan['specs']) == 410 and len(plan['groups']) == 240
        and plan['lengths'] == {'dense': 58573455360, 'packed': 16535715840}, 'Exact original full plan required')
    dense = [name for name, spec in plan['specs'].items() if spec['layer'] // 10 == rank]
    groups = [key for key, spec in plan['groups'].items() if spec['layer'] // 10 == rank]
    names = dense + [key + '::' + suffix for key in groups for suffix in ('q', 'scales')]
    require(len(dense) == (69 if rank in (0, 3) else 68) and len(groups) == 40
        and all(type(plan['specs'][name]['layer']) is int for name in dense)
        and set(plan['specs'][name]['layer'] for name in dense) == set(range(rank * 10, rank * 10 + 10)),
        'Exact ten-layer physical assignment required')
    ranges = {name: list(plan['layout'][name]) for name in names}
    for name, (region, offset, size) in ranges.items():
        require(region == ('dense' if name in plan['specs'] else 'packed')
            and type(offset) is int and type(size) is int and offset >= 0 and size > 0
            and offset + size <= plan['lengths'][region], 'Assigned range outside original backing')
    for region in ('dense', 'packed'):
        intervals = sorted((offset, offset + size) for r, offset, size in ranges.values() if r == region)
        require(all(a[1] <= b[0] for a, b in zip(intervals, intervals[1:])), 'Assigned byte ranges overlap')
    return {'rank': rank, 'layers': list(range(rank * 10, rank * 10 + 10)), 'dense_names': dense,
        'packed_group_keys': groups, 'packed_names': names[len(dense):], 'ranges': ranges}


def execution_gate(path, rank):
    require('torch' not in sys.modules, 'Owned admission must precede Torch')
    require(type(rank) is int and rank in range(6), 'Exact physical rank required before imports')
    path = Path(path).resolve(); manifest = json.loads(path.read_text())
    require(manifest['id'] == IDENT and manifest['kind'] == 'ROOT_shared_frozen_assigned_six_preparation_manifest_v1'
        and manifest['shared_backing_plan'] == PLAN_REF
        and manifest['expected_build_receipts'] == EXPECTED_BUILD_RECEIPTS,
        'Exact original source/plan/expected byte receipts required before imports')
    gate_path = LAB / 'orchestration' / (GATE_MODULE + '.py')
    require(manifest['source_sha256'][str(gate_path.relative_to(ROOT))] == digest(gate_path)
        and manifest['source_sha256'][str(Path(__file__).resolve().relative_to(ROOT))] == digest(__file__),
        'Exact writer and parent gate source identities required')
    sys.path.insert(0, str(gate_path.parent))
    gate = importlib.import_module(GATE_MODULE)
    require(Path(gate.__file__).resolve() == gate_path, 'Exact parent gate import required')
    bundle = gate.writer_gate(path, rank)
    require('torch' not in sys.modules and bundle['manifest'] == manifest
        and bundle['assignment'] == assignment(bundle['plan'], rank), 'Actual owned gate and assignment differ')
    require(os.environ.get('QAT_LAB_GPU_LEASE') == '1'
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '0,1,2,3,4,5'
        and os.environ.get('CUDA_DEVICE_ORDER') == 'PCI_BUS_ID'
        and all(os.environ.get(name) == '4' for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'))
        and os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS') == '8'
        and os.environ.get('CUDA_DEVICE_MAX_COPY_CONNECTIONS') == '8'
        and os.environ.get('PYTORCH_ALLOC_CONF') == 'backend:cudaMallocAsync'
        and os.environ.get('PYTORCH_CUDA_ALLOC_CONF') == 'backend:cudaMallocAsync',
        'Exact owned per-writer environment required before Torch')
    return bundle


class BorrowedAssignedCreator:
    """Own mappings only; parent owns FDs, publication and all seals."""
    def __init__(self, provider, plan, fd_links, owner, selected):
        provider.require_owner(owner)
        self.plan, self.selected = plan, selected
        self._maps, self._fds, self._views = {}, [], []
        try:
            for region in ('dense', 'packed'):
                if not any(entry[0] == region for entry in selected['ranges'].values()): continue
                fd = provider._open_owner_fd(fd_links[region], owner, plan['lengths'][region], False)
                self._fds.append(fd)
                self._maps[region] = mmap.mmap(fd, plan['lengths'][region], flags=mmap.MAP_SHARED,
                    prot=mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            self.close(); raise

    def creator_view(self, name):
        require(name in self.selected['ranges'], 'Writer may touch only its exact assigned names')
        region, offset, size = self.selected['ranges'][name]
        require(list(self.plan['layout'][name]) == [region, offset, size], 'Assigned range changed')
        view = memoryview(self._maps[region])[offset:offset + size]
        self._views = [ref for ref in self._views if ref() is not None]
        self._views.append(weakref.ref(view))
        return view

    def close(self):
        require(not any(ref() is not None for ref in self._views), 'Release all creator Tensor/view owners before unmapping')
        for mapping in self._maps.values():
            if not mapping.closed: mapping.close()
        for fd in self._fds: os.close(fd)
        self._maps.clear(); self._fds.clear()


def creator_functions(provider, rank, timings):
    """Counted iterator/preflight changes; original numerical statements retained."""
    require(digest(provider.__file__) == PROVIDER_SHA, 'Pinned original provider source required')
    namespace = dict(vars(provider))
    namespace.update(assigned_specs=lambda plan: {name: plan['specs'][name]
        for name in assignment(plan, rank)['dense_names']},
        assigned_groups=lambda plan: {name: plan['groups'][name]
            for name in assignment(plan, rank)['packed_group_keys']})
    original_hash = provider._hash_tensor
    def timed_hash(value):
        start = time.monotonic_ns()
        try: return original_hash(value)
        finally: timings['hash_ns'] += time.monotonic_ns() - start
    def timed_copy(target, value):
        start = time.monotonic_ns()
        try: return target.copy_(value)
        finally: timings['CPU_target_copy_ns'] += time.monotonic_ns() - start
    namespace.update(_hash_tensor=timed_hash, timed_copy=timed_copy)
    copy_tree = ast.parse(inspect.getsource(provider._copy_creator)); count = 0
    for node in ast.walk(copy_tree):
        if isinstance(node, ast.Expr) and ast.unparse(node) == 'target.copy_(value)':
            node.value = ast.parse('timed_copy(target, value)', mode='eval').body; count += 1
    require(count == 1, 'Only original target copy timing seam required')
    exec(compile(ast.fix_missing_locations(copy_tree), __file__, 'exec'), namespace)
    dense_tree = ast.parse(inspect.getsource(provider.build_dense_creator)); count = 0
    for node in ast.walk(dense_tree):
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "plan['specs'].items()":
            node.iter = ast.parse('assigned_specs(plan).items()', mode='eval').body; count += 1
    require(count == 1, 'Only original dense iterator assignment may change')
    exec(compile(ast.fix_missing_locations(dense_tree), __file__, 'exec'), namespace)
    packed_tree = ast.parse(inspect.getsource(provider.build_prepared_creator))
    function = packed_tree.body[0]
    start = next(i for i, node in enumerate(function.body)
        if isinstance(node, ast.Assign) and ast.unparse(node) == 'hashes = {}')
    require(start == 6, 'Original packed ownership prefix shape changed')
    function.body = function.body[start:]
    function.args = ast.parse('def f(backing, plan, device, owner, gpu): pass').body[0].args
    count = 0
    for node in ast.walk(packed_tree):
        if isinstance(node, ast.For) and ast.unparse(node.iter) == "plan['groups'].items()":
            node.iter = ast.parse('assigned_groups(plan).items()', mode='eval').body; count += 1
        if isinstance(node, ast.Constant) and node.value == 'original240_native_prepared_q_scales_copied':
            node.value = 'original_assigned40_native_prepared_q_scales_copied'
    require(count == 1, 'Only original packed iterator assignment may change')
    exec(compile(ast.fix_missing_locations(packed_tree), __file__, 'exec'), namespace)
    return namespace['build_dense_creator'], namespace['build_prepared_creator']


def require_complete(selected, dense, packed, expected):
    require(set(dense) == set(selected['dense_names']) and set(packed) == set(selected['packed_names'])
        and set(expected) == set(dense) | set(packed)
        and {**dense, **packed} == expected, 'Every assigned original raw byte hash must match; partial writer refused')


def build_assigned_branches(provider, plan, fd_links, owner, selected, device, gpu, torch):
    """Two disjoint mappings/namespaces; only the packed thread owns native caches."""
    results, errors, branch_clocks = {}, {}, {}
    def branch(region):
        creator = None
        branch_clocks[region + '_start'] = clock()
        timings = {'CPU_target_copy_ns': 0, 'hash_ns': 0}
        try:
            own = {**selected, 'ranges': {name: entry for name, entry in selected['ranges'].items()
                if entry[0] == region}}
            creator = BorrowedAssignedCreator(provider, plan, fd_links, owner, own)
            dense_fn, packed_fn = creator_functions(provider, selected['rank'], timings)
            if region == 'dense':
                hashes = dense_fn(creator, plan, provider.native.BASE)['tensor_sha256']
            else:
                with torch.cuda.device(device):
                    hashes = packed_fn(creator, plan, device, owner, gpu)['tensor_sha256']
                    torch.cuda.synchronize(device)
                    cache = provider.native.cache_readout()
                    require(cache['CPU_projection_entries'] == 0 and cache['GPU_projection_entries'] == 0,
                        'Original native caches must be empty before creator release')
            results[region] = {'hashes': hashes, 'timings': timings}
        except BaseException:
            errors[region] = traceback.format_exc()  # Do not retain exception frames/Tensor owners.
        finally:
            if region == 'packed':
                try: provider.native.clear_native_marlin_caches()
                except BaseException: errors['packed_cache_clear'] = traceback.format_exc()
            if creator is not None:
                try: creator.close()
                except BaseException: errors[region + '_close'] = traceback.format_exc()
            branch_clocks[region + '_end'] = clock()
    packed_thread = threading.Thread(target=branch, args=('packed',), name='assigned-packed-creator')
    packed_thread.start()
    try: branch('dense')
    finally: packed_thread.join()
    if errors or set(results) != {'dense', 'packed'}:
        failure = ValueError('Assigned branch failed: ' + json.dumps(errors))
        failure.branch_clocks, failure.branch_errors = branch_clocks, errors
        raise failure
    return results, branch_clocks


def write_result(artifact, rank, row):
    with (artifact / f'rank-{rank}.json').open('x') as stream:
        json.dump(row, stream, sort_keys=True, indent=2); stream.write('\n')


def worker(path, rank):
    overall_start = clock()
    bundle = execution_gate(path, rank)  # No Torch/model/FD writes before actual owned gate.
    manifest, owner, selected = bundle['manifest'], bundle['owner'], bundle['assignment']
    artifact = Path(manifest['resource_request']['artifact_root'])
    row = {'kind': 'shared_frozen_assigned_six_writer_result_v1', 'status': 'failed',
        'rank': rank, 'physical_index': rank, 'manifest_sha256': digest(path), 'owner': owner,
        'writer': bundle['writer'], 'source_sha256': manifest['source_sha256'], 'plan': manifest['shared_backing_plan'],
        'assigned_layers': selected['layers'], 'assigned_ranges': selected['ranges'],
        'optimizer_steps': 0, 'original_bytes_equal': False, 'writable_aliases_released': False,
        'mappings_closed': False, 'clocks': {'overall_start': overall_start}}
    native = None
    try:
        import torch
        import shared_frozen_native_provider_v1 as provider
        from qat_load_probe import verify_rank_gpu
        torch.set_num_threads(4); torch.set_num_interop_threads(1)
        gpu = verify_rank_gpu(rank)
        require(gpu['uuid'] == manifest['resource_request']['gpu_uuids'][rank], 'Actual physical GPU UUID differs')
        torch.cuda.set_device(rank); device = torch.device('cuda', rank)
        require(torch.cuda.memory.get_allocator_backend() == 'cudaMallocAsync', 'Actual allocator differs')
        gpu_before = torch.cuda.mem_get_info(device)
        require(gpu_before[0] >= CONTRACT['GPU_free_reserve_bytes'], 'GPU reserve unavailable')
        torch.cuda.reset_peak_memory_stats(device)
        plan = provider._checked_plan(bundle['plan'])
        require(assignment(plan, rank) == selected, 'Original checked plan changed assignment')
        native = provider.native
        row['actual_GPU'] = gpu; row['GPU_uuid'] = gpu['uuid']
        branches, branch_clocks = build_assigned_branches(provider, plan, bundle['fd_links'], owner,
            selected, device, gpu, torch)
        row['clocks'].update(branch_clocks)
        dense, packed = branches['dense']['hashes'], branches['packed']['hashes']
        require_complete(selected, dense, packed, bundle['expected_hashes'])
        native.clear_native_marlin_caches()
        cache = native.cache_readout()
        require(cache['CPU_projection_entries'] == 0 and cache['GPU_projection_entries'] == 0,
            'Original native caches must be empty before creator release')
        row.update(dense_tensor_sha256=dense, packed_tensor_sha256=packed,
            descriptors={name: plan['descriptors'][name] for name in selected['ranges']},
            original_bytes_equal=True, writable_aliases_released=True, mappings_closed=True,
            caches_empty=True, copy_hash_timings={name: value['timings'] for name, value in branches.items()},
            preparation_schedule='CPU_dense_main_and_GPU_packed_thread_with_separate_region_mappings',
            both_branches_joined=True, allocator_backend='cudaMallocAsync',
            CUDA_connection_environment_before_Torch={'CUDA_DEVICE_MAX_CONNECTIONS': '8',
                'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'},
            torch_peak_allocated_device_bytes=torch.cuda.max_memory_allocated(device),
            torch_peak_reserved_device_bytes=torch.cuda.max_memory_reserved(device))
        require(max(row['torch_peak_allocated_device_bytes'], row['torch_peak_reserved_device_bytes'])
            <= CONTRACT['TORCH_peak_limit_bytes'], 'Actual Torch peak cap exceeded')
        gpu_after = torch.cuda.mem_get_info(device)
        require(gpu_after[0] >= CONTRACT['GPU_free_reserve_bytes'], 'Final GPU reserve unavailable')
        row['GPU_memory_stage_samples'] = {'before': {'free_bytes': gpu_before[0], 'total_bytes': gpu_before[1]},
            'after': {'free_bytes': gpu_after[0], 'total_bytes': gpu_after[1]}}
        row['clocks']['closed'] = clock(); row['status'] = 'pass'
    except BaseException as error:
        row['clocks'].update(getattr(error, 'branch_clocks', {}))
        if hasattr(error, 'branch_errors'): row['branch_errors'] = error.branch_errors
        row['error'] = traceback.format_exc()
        raise
    finally:
        if native is not None: native.clear_native_marlin_caches()
        row['clocks']['overall_end'] = clock()
        write_result(artifact, rank, row)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--rank', type=int)
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'kind': 'shared_frozen_assigned_six_preparation_CPU_dry_v1',
            'GPU_runtime_actions': 0, 'Torch_imported': 'torch' in sys.modules, 'contract': CONTRACT})); return
    require(args.manifest is not None and args.rank is not None, 'Exact owned manifest and rank required')
    worker(args.manifest.resolve(), args.rank)


if __name__ == '__main__': main()
