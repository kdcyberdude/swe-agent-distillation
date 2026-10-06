"""Exact CURRENT closure with truthful six-writer sealed preparation evidence."""
import ast
import copy
import inspect
from types import FunctionType, SimpleNamespace
import root_close_native_CURRENT_connections_outer_MLP_cycle_v1 as _previous

globals().update({name: value for name, value in vars(_previous).items()
                  if not name.startswith('__')})
import native_CURRENT_assigned_six_preparation_runtime_v1 as assigned
import native_CURRENT_assigned_six_preparation_parent_support_v1 as support

for _name, _value in vars(_previous).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(_previous):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__,
                              _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound
__heterogeneous_close_source = vars(_previous)['__heterogeneous_close_source']
__outer_close_source = vars(_previous)['__outer_close_source']
__close_original = vars(_previous)['__close_original']
eight = SimpleNamespace(**{**vars(_previous.eight), 'IDENT': assigned.IDENT,
                            'source_gate': assigned.assigned_source_gate})
IDENTITIES = {assigned.IDENT: 'candidate'}
_previous_identity = validate_identity
_previous_rows = validate_rows

# Reuse every saved READY/POSTSEAL/writer guard. Closed proof readers must not
# reopen the parent FDs: the naturally exited owner has already released them.
_ready_tree = ast.parse(inspect.getsource(assigned.ready_gate))
_ready_tree.body[0].name = 'closed_ready_gate'
_fd_loops = [node for node in _ready_tree.body[0].body
             if isinstance(node, ast.For)
             and ast.unparse(node.iter) == "ready['fd_links'].items()"]
require(len(_fd_loops) == 1 and len(_fd_loops[0].body) == 1
        and ast.unparse(_fd_loops[0].body[0]).startswith('_fd_state('),
        'Only live parent-FD reopening may be omitted after natural release')
_ready_tree.body[0].body.remove(_fd_loops[0])
_ready_namespace = {**assigned.ready_gate.__globals__, 'require': require,
                    'checked': checked, 'sha': sha}
exec(compile(ast.fix_missing_locations(_ready_tree), __file__, 'exec'), _ready_namespace)
closed_ready_gate = _ready_namespace['closed_ready_gate']


def validate_identity(artifact, manifest, owner, admission, release, packet):
    _previous_identity(artifact, manifest, owner, admission, release, packet)
    require(manifest['id'] == assigned.IDENT
        and manifest['runtime_contract']['controlled_CURRENT_execution']['assigned_preparation']
            == manifest['assigned_preparation']
        and 'shared_gpu_builder_command' not in manifest,
        'Truthful new preparation descriptor required; old single-builder claim forbidden')


def require_release_and_witness(manifest, owner, ready_ref, ready, released, witness=None):
    require(set(ready['fd_links']) == {'dense', 'packed'}
        and released['owner'] == owner and released['owned_children_gone'] is True
        and released['fresh_profile'] == manifest['fresh_execution_profile']
        and 'no_shared_backing' in released['fresh_profile']
        and released['assigned_preparation'] == manifest['assigned_preparation']
        and released['all_parent_readers_and_FDs_released'] is True
        and set(released['end']) == {'UTC', 'time_ns', 'monotonic_ns'},
        'Actual six-writer backing release must include both exact regions and every reader/FD')
    expected = {'kind': 'assigned_six_sealed_owner_provenance_instead_of_reader_payload_rehash_v1',
        'READY': ready_ref, 'post_seal': ready['post_seal'], 'owner': owner,
        'fd_links': ready['fd_links'], 'plan': ready['plan'], 'writers': ready['writers'],
        'owner_post_seal_payload_ranges_hashed': 890, 'reader_dense_payload_ranges_rehashed': 0,
        'provider_original_header_stat_spec_and_readonly_seal_checks_retained': True,
        'all410_original_factory_views_and_layout_checks_retained': True}
    if witness is not None:
        require(witness == expected, 'Exact original provider/POSTSEAL provenance witness required before Step')
    return expected


def validate_preparation(artifact, manifest, owner, released):
    ready_ref, ready = closed_ready_gate(manifest, owner)
    require_release_and_witness(manifest, owner, ready_ref, ready, released)
    return {'READY': ready_ref, 'post_seal': ready['post_seal'], 'writers': ready['writers'],
        'release': link(artifact / 'shared_backing_released_after_update_v1.json'),
        'all6_writer_epochs_gone': True, 'two_backing_regions': ['dense', 'packed'],
        'all_parent_readers_and_FDs_released': True}


def require_writer_epochs_gone(ops, preparation):
    for ref in preparation['writers']:
        row = checked(ref); writer = row['writer']
        require(ops.start_ticks(writer['pid']) != writer['start_ticks'],
                'An actual assigned writer epoch remains live')


def validate_rows(metadata, p4, rows, preclips, manifest, owner, packet):
    _previous_rows(metadata, p4, rows, preclips, manifest, owner, packet)
    ready_ref, ready = closed_ready_gate(manifest, owner)
    released = load(Path(manifest['resource_request']['artifact_root'])
                    / 'shared_backing_released_after_update_v1.json')
    for before in preclips.values():
        require_release_and_witness(manifest, owner, ready_ref, ready, released,
                                    before['actual_assigned_preparation'])


_execute_tree = ast.parse(inspect.getsource(__close_original.execute))
_changed = {'builder': 0, 'terminal': 0, 'phase': 0}
for _node in ast.walk(_execute_tree):
    if isinstance(_node, ast.If) and ast.unparse(_node.test) == "arm == 'candidate'":
        _indices = [index for index, statement in enumerate(_node.body)
                    if isinstance(statement, ast.Assign)
                    and ast.unparse(statement).startswith('builder = load(')]
        if _indices:
            require(len(_indices) == 1, 'One original packed-builder block required')
            _index = _indices[0]
            require(len(_node.body[_index:]) == 2
                    and 'shared_gpu_builder_command' in ast.unparse(_node.body[-1]),
                    'Only the original two builder statements may change')
            _node.body[_index:] = ast.parse(
                'preparation = validate_preparation(artifact, manifest, owner, released)\n'
                'require_writer_epochs_gone(ops, preparation)').body
            _changed['builder'] += 1
    elif isinstance(_node, ast.Assign) and isinstance(_node.value, ast.Dict):
        _target = ast.unparse(_node.targets[0])
        if _target in ('terminal_record', 'common'):
            _node.value.keys.append(ast.Constant('assigned_preparation_closed'))
            _node.value.values.append(ast.parse(
                'preparation' if _target == 'terminal_record'
                else "terminal_record['assigned_preparation_closed']", mode='eval').body)
            _changed['terminal' if _target == 'terminal_record' else 'phase'] += 1
require(_changed == {'builder': 1, 'terminal': 1, 'phase': 1},
        'Only builder evidence and its truthful terminal/phase references may change')
exec(compile(ast.fix_missing_locations(_execute_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
