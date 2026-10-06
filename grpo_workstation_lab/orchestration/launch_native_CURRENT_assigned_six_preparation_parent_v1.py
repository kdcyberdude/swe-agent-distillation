"""Default-off CURRENT startup successor; original long dispatch and math retained."""
from types import FunctionType, SimpleNamespace
import launch_native_CURRENT_connections_outer_MLP_parent_v1 as __parent_source

globals().update({name: value for name, value in vars(__parent_source).items() if not name.startswith('__')})
for _private in ('__heterogeneous_parent_source', '__outer_parent_source', '__eight_parent_source', '__environment_source_v5'):
    globals()[_private] = vars(__parent_source)[_private]
import native_CURRENT_assigned_six_preparation_parent_support_v1 as support

PARENT_PACKET = support.PACKET
IDENTITIES = {'candidate': (support.IDENT, 29855)}
# Only the execution ID changes here; original numerical gates/packet remain
# independent of the new declared startup source/proof boundary.
eight = SimpleNamespace(**{**vars(__parent_source.eight), 'IDENT': support.IDENT})
_changes = {'entry': 0, 'runtime': 0}
for _name, _value in vars(__parent_source).items():
    if not isinstance(_value, FunctionType) or _value.__globals__ is not vars(__parent_source): continue
    _constants = []
    for _constant in _value.__code__.co_consts:
        if _constant == 'adapters/native_CURRENT_connections_outer_MLP_update_v1.py':
            _constant = 'adapters/native_CURRENT_assigned_six_preparation_update_v1.py'; _changes['entry'] += 1
        _constants.append(_constant)
    _names = []
    for _global in _value.__code__.co_names:
        if _global == 'native_CURRENT_connections_outer_MLP_runtime_v1':
            _global = 'native_CURRENT_assigned_six_preparation_runtime_v1'; _changes['runtime'] += 1
        _names.append(_global)
    _bound = FunctionType(_value.__code__.replace(co_consts=tuple(_constants), co_names=tuple(_names)),
        globals(), _value.__name__, _value.__defaults__, _value.__closure__)
    _bound.__kwdefaults__ = _value.__kwdefaults__; globals()[_name] = _bound
c.require(_changes['entry'] > 0 and _changes['runtime'] > 0, 'Only new child-entry and CPU-runtime import seams required')
_assigned_previous_build, _assigned_previous_candidate_gate = build, candidate_source_gate


def candidate_source_gate(manifest):
    _assigned_previous_candidate_gate(manifest)
    added = support.assigned_preparation_gate(manifest)
    for name, digest in added['source_sha256'].items():
        c.require(name not in manifest['source_sha256'] or manifest['source_sha256'][name] == digest,
            'New startup cannot replace original numerical source/proof pins')
        manifest['source_sha256'][name] = digest


def build(args):
    manifest, ready = _assigned_previous_build(args)
    if manifest is None: return manifest, ready  # Whole original fallback before backing/provider construction.
    c.require(manifest['id'] == support.IDENT and manifest['controlled_arm'] == 'candidate', 'One new controlled startup namespace required')
    manifest['shared_backing_ready_path'] = str(support.O / 'assigned_six_READY_v1.json')
    manifest.pop('shared_gpu_builder_command', None)
    manifest.pop('shared_native_prepared_GPU_builder_authorized', None)
    plan, rows, _ = support.component.original_inputs()
    manifest['assigned_preparation_assignments'] = rows
    manifest['assigned_preparation_expected_build_receipts'] = support.leaf.EXPECTED_BUILD_RECEIPTS
    manifest['assigned_preparation_writer_commands'] = [['/usr/bin/python3', str(support.ENTRY), '--assigned-writer',
        '--execute', '--manifest', str(support.O / 'manifest.json'), '--rank', str(rank)] for rank in range(6)]
    c.require(manifest['resource_request'] == {**support.FULL_RESOURCE, 'artifact_root': str(support.O),
        'gpu_uuids': list(support.component.UUIDS)}, 'Unchanged full-training resource contract required')
    return manifest, ready


def candidate_coordinator(manifest, command):
    owner = c.load(Path(manifest['resource_request']['artifact_root']) / 'parent_owned_v1.json')
    with support.prepared_backing(manifest, owner):
        process = support.subprocess.Popen(command, env=os.environ.copy())
        code = process.wait(timeout=manifest['resource_request']['timeout_seconds'] - 90)
        c.require(code == 0, 'Original all6 update/export reader command must succeed')


def controlled_allowed(manifest, worker, command):
    return [worker, command, [str(R / 'benchmarks/.venv/bin/python'), *command]]


def build_packed(path):
    raise RuntimeError('Original singleGPU0 creator is not an assigned-six execution entry')


if __name__ == '__main__': main()
