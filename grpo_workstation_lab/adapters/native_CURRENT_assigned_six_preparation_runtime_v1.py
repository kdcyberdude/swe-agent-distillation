"""Startup-only six-writer/POSTSEAL adapter; numerical CURRENT core unchanged.

No Torch, descriptors, payloads or runtime actions on import. The owner hashes
all 890 sealed ranges once; readers verify that exact immutable object/proof.
"""
import ast
import copy
import fcntl
import importlib
import inspect
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace
import textwrap
import time

import native_CURRENT_connections_outer_MLP_runtime_v1 as __previous
import native_CURRENT_shared_MLP_stream_runtime_v1 as __core
import native_CURRENT_connections_outer_MLP_configuration_v1 as __configuration
import shared_frozen_assigned_six_preparation_worker_v1 as __creator

globals().update({name: value for name, value in vars(__previous).items() if not name.startswith('__')})
IDENT = 'RESUMNATIVEK6UPDATECURRENTASSIGNEDSIXPREP1'
SUPPORT_MODULE = 'native_CURRENT_assigned_six_preparation_parent_support_v1'
WRITER_KIND = 'shared_frozen_assigned_six_training_writer_result_v1'
ASSIGNED_PACKET = LAB / 'reports/native_CURRENT_assigned_six_preparation_parent_v1_CPU_preparation.json'


def parent_support(manifest):
    path = LAB / 'orchestration' / (SUPPORT_MODULE + '.py')
    require(manifest['source_sha256'].get(str(path.relative_to(ROOT))) == sha(path),
        'Exact assigned preparation parent support must be manifest pinned')
    import sys
    sys.path.insert(0, str(path.parent))
    module = importlib.import_module(SUPPORT_MODULE)
    require(Path(module.__file__).resolve() == path, 'Exact owned parent-support module required')
    return module


def assigned_source_gate(manifest, *, require_pins=True):
    old = __previous.gate.source_gate(manifest, require_pins=require_pins)
    added = parent_support(manifest).assigned_preparation_gate(manifest)
    require(all(name not in old['source_sha256'] or old['source_sha256'][name] == digest
        for name, digest in added['source_sha256'].items()), 'Startup sidecar cannot replace immutable numeric sources')
    return {**old, **added, 'source_sha256': {**old['source_sha256'], **added['source_sha256']}}


def configure_worker(path):
    """Same admitted connection configuration; only the new execution ID differs."""
    require(__configuration._CONFIGURED is None, 'One fresh per-process connection configuration required')
    namespace = {**vars(__configuration), 'IDENT': IDENT}
    configured = bound(__configuration.configure_worker, namespace)(path)
    # Original attention code reads this existing process state via snapshot().
    # No function, numeric backend or registry is replaced.
    __configuration._CONFIGURED = dict(namespace['_CONFIGURED'])
    return configured


def _fd_state(entry, owner, size):
    path = Path(entry['path'])
    require(path.parent == Path('/proc') / str(owner['main_pid']) / 'fd' and path.name.isdecimal(),
        'Only exact live owner fd paths admitted')
    fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
    try:
        info = os.fstat(fd); seals = fcntl.fcntl(fd, getattr(fcntl, 'F_GET_SEALS', 1034))
        require([info.st_dev, info.st_ino, info.st_size] == entry['fstat'] and info.st_size == size
            and seals & 15 == 15, 'Same exact owner sealed object/stat/length required')
        return {'fstat': list(entry['fstat']), 'all_four_seals': True}
    finally: os.close(fd)


def _writer_epoch_gone(writer):
    try: actual = int((Path('/proc') / str(writer['pid']) / 'stat').read_text().rsplit(')', 1)[1].split()[19])
    except FileNotFoundError: return True
    return actual != writer['start_ticks']


def ready_gate(manifest, owner):
    """Bind truthful six-writer READY to an owner POST-SEAL full890 byte witness."""
    artifact = Path(manifest['resource_request']['artifact_root'])
    path = Path(manifest['shared_backing_ready_path'])
    require(manifest['id'] == IDENT and artifact == LAB / 'experiments' / IDENT
        and owner['unit'] == manifest['unit']
        and path == artifact / 'assigned_six_READY_v1.json', 'Exact new generated READY namespace/path required')
    deadline = time.monotonic() + 180
    while not path.exists() and time.monotonic() < deadline: time.sleep(.1)
    ref = {'path': str(path), 'sha256': sha(path)}; ready = checked(ref)
    require(set(ready) == {'kind', 'source_sha256', 'owner', 'manifest_sha256', 'plan', 'fd_links',
            'all_four_seals', 'post_seal', 'writers'} and ready['kind'] == 'shared_frozen_assigned_six_READY_v1'
        and ready['owner'] == owner and ready['source_sha256'] == manifest['source_sha256']
        and ready['manifest_sha256'] == sha(artifact / 'manifest.json')
        and ready['plan'] == manifest['shared_backing_plan'] == __creator.PLAN_REF
        and ready['all_four_seals'] is True and set(ready['fd_links']) == {'dense', 'packed'}
        and ready['post_seal']['path'] == str(artifact / 'assigned_six_post_seal_v1.json'),
        'Truthful source/manifest/owner-bound assigned READY required; no old creator receipts')
    post = checked(ready['post_seal']); plan = checked(ready['plan'])
    require(set(post) == {'kind', 'source_sha256', 'owner', 'manifest_sha256', 'plan', 'fd_links',
            'all_four_seals', 'expected_build_receipts', 'tensor_sha256', 'descriptors', 'writers',
            'all_writers_exited', 'post_seal_hashes_exact'}
        and post['kind'] == 'shared_frozen_assigned_six_POSTSEAL_v1'
        and all(post[key] == ready[key] for key in ('source_sha256', 'owner', 'manifest_sha256', 'plan',
            'fd_links', 'all_four_seals', 'writers'))
        and post['all_writers_exited'] is post['post_seal_hashes_exact'] is True
        and post['expected_build_receipts'] == __creator.EXPECTED_BUILD_RECEIPTS
        and post['descriptors'] == plan['descriptors'] and len(post['writers']) == 6,
        'Owner POST-SEAL full890 witness must bind the same exact READY objects/source/plan')
    expected = {}
    for link in __creator.EXPECTED_BUILD_RECEIPTS.values():
        expected.update(checked(link)['raw_hashes']['tensor_sha256'])
    require(len(expected) == 890 and set(expected) == set(plan['layout'])
        and post['tensor_sha256'] == expected, 'All410 dense and480 original prepared hashes required')
    for rank, link in enumerate(post['writers']):
        require(link['path'] == str(artifact / f'rank-{rank}.json'), 'Exact assigned writer result path required')
        row = checked(link); selected = __creator.assignment(plan, rank)
        started = json.loads((artifact / f'writer-started-rank-{rank}.json').read_text())
        require(row['kind'] == WRITER_KIND and row['status'] == 'pass'
            and row['rank'] == row['physical_index'] == rank
            and row['GPU_uuid'] == row['actual_GPU']['uuid'] == __configuration.UUIDS[rank]
            and row['writer'] == started and started['rank'] == rank
            and started['manifest_sha256'] == post['manifest_sha256']
            and started['control_group'] == owner['control_group'] and started['invocation_id'] == owner['invocation_id']
            and row['owner'] == owner and row['manifest_sha256'] == post['manifest_sha256']
            and row['source_sha256'] == post['source_sha256'] and row['plan'] == post['plan']
            and row['assigned_layers'] == selected['layers'] and row['assigned_ranges'] == selected['ranges']
            and row['descriptors'] == {name: plan['descriptors'][name] for name in selected['ranges']}
            and all(row[key] is True for key in ('original_bytes_equal', 'writable_aliases_released',
                'mappings_closed', 'caches_empty', 'both_branches_joined')) and row['optimizer_steps'] == 0
            and row['allocator_backend'] == 'cudaMallocAsync'
            and row['CUDA_connection_environment_before_Torch'] == {'CUDA_DEVICE_MAX_CONNECTIONS': '8',
                'CUDA_DEVICE_MAX_COPY_CONNECTIONS': '8'}
            and 0 <= row['torch_peak_allocated_device_bytes'] <= row['torch_peak_reserved_device_bytes'] <= 8 * 2**30
            and _writer_epoch_gone(started), 'Exact source/owner/UUID/success/exited assigned writer required')
        __creator.require_complete(selected, row['dense_tensor_sha256'], row['packed_tensor_sha256'],
            {name: expected[name] for name in selected['ranges']})
    for region, entry in ready['fd_links'].items(): _fd_state(entry, owner, plan['lengths'][region])
    return ref, ready


def post_seal_witness(runtime, ready):
    plan = checked(ready['plan'])
    require(json.dumps(runtime.provider.plan, sort_keys=True) == json.dumps(plan, sort_keys=True),
        'Original readonly provider must validate complete current header/stat/spec-derived plan')
    return {'kind': 'assigned_six_sealed_owner_provenance_instead_of_reader_payload_rehash_v1',
        'READY': runtime.ready_link, 'post_seal': ready['post_seal'], 'owner': ready['owner'],
        'fd_links': ready['fd_links'], 'plan': ready['plan'], 'writers': ready['writers'],
        'owner_post_seal_payload_ranges_hashed': 890, 'reader_dense_payload_ranges_rehashed': 0,
        'provider_original_header_stat_spec_and_readonly_seal_checks_retained': True,
        'all410_original_factory_views_and_layout_checks_retained': True}


for _name, _value in vars(__previous).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(__previous):
        globals()[_name] = bound(_value, globals())
gate = SimpleNamespace(**{**vars(__previous.gate), 'source_gate': assigned_source_gate})
_methods = {name: bound(value, globals()) if isinstance(value, FunctionType) else value
    for name, value in vars(__previous.CurrentRuntime).items() if name not in ('__dict__', '__weakref__')}
_configure_tree = ast.parse(textwrap.dedent(inspect.getsource(__core.CurrentRuntime.configure)))
_changes = 0
for _node in ast.walk(_configure_tree):
    if isinstance(_node, ast.Call) and ast.unparse(_node.func) == 'common.ready_gate':
        _node.func = ast.Name('ready_gate', ast.Load()); _changes += 1
_body = _configure_tree.body[0].body
_index = next(index for index, node in enumerate(_body) if isinstance(node, ast.Assign)
    and ast.unparse(node).startswith("dense = checked(ready['build_receipts']['dense'])"))
require(_changes == 1 and len(_body[_index:]) == 4
    and isinstance(_body[-1], ast.For) and ast.unparse(_body[-1].iter) == "self.provider.plan['specs'].items()",
    'Only original READY and trailing410 payload-hash loop may change')
_body[_index:] = ast.parse('self.assigned_preparation_witness = post_seal_witness(self, ready)').body
_scope = dict(globals()); exec(compile(ast.fix_missing_locations(_configure_tree), __file__, 'exec'), _scope)
_methods['configure'] = bound(_scope['configure'], globals())
_before_tree = copy.deepcopy(__previous._heterogeneous_before_tree); _changes = 0
for _node in ast.walk(_before_tree):
    if isinstance(_node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'scope_closed_before_inspection'
            for key in _node.keys):
        _node.keys.append(ast.Constant('actual_assigned_preparation'))
        _node.values.append(ast.parse('self.assigned_preparation_witness', mode='eval').body); _changes += 1
require(_changes == 1, 'Only preparation provenance metadata appended before original raw/Step guard')
_scope = dict(globals()); exec(compile(ast.fix_missing_locations(_before_tree), __file__, 'exec'), _scope)
_methods['before_clip'] = bound(_scope['before_clip'], globals())
CurrentRuntime = type('CurrentRuntime', (), _methods)
_prior_contract = CurrentRuntime.runtime_contract
_prior_parent_ready = parent_cpu_ready


def runtime_contract(self, args):
    value = _prior_contract(self, args)
    value['controlled_CURRENT_execution'] = {**value['controlled_CURRENT_execution'],
        'assigned_preparation': self.manifest['assigned_preparation']}
    return value


def parent_cpu_ready(args, manifest, selected, earned_original_gate=None):
    value = _prior_parent_ready(args, manifest, selected, earned_original_gate)
    profile = value['runtime_contract']['controlled_CURRENT_execution']
    value['runtime_contract']['controlled_CURRENT_execution'] = {**profile,
        'assigned_preparation': manifest['assigned_preparation']}
    return value


def require_ready_unchanged(self):
    if self.ready_link is not None:
        ready = checked(self.ready_link)
        actual, _ = ready_gate(self.manifest, ready['owner'])
        require(actual == self.ready_link, 'Generated assigned READY/provenance bytes changed before Step/end')


def run_assigned_writer(path, rank):
    manifest = json.loads(Path(path).read_text())
    require(manifest['id'] == IDENT, 'Exact new training preparation namespace required')
    return parent_support(manifest).run_writer(Path(path), rank)


CurrentRuntime.runtime_contract = runtime_contract
CurrentRuntime.require_ready_unchanged = require_ready_unchanged
