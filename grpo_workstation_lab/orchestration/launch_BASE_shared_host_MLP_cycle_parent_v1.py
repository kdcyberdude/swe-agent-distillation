"""HELD exact BASE shared+MLP successor; all creation/teardown charged to C."""
import time
MLP_ENTRY_STARTED = time.monotonic_ns()
import ast
import copy
from pathlib import Path
import launch_BASE_shared_host_cycle_parent_v2 as _old
import launch_BASE_shared_host_cycle_ROOT_v1 as _root_boundary
import BASE_shared_host_MLP_cycle_common_v1 as _MLP_common

globals().update({name: value for name, value in vars(_old).items() if not name.startswith('__')})
tree = copy.deepcopy(_old.tree)
_changes = {'common': 0, 'worker': 0, 'identity': 0, 'sources': 0, 'timer': 0, 'CLI': 0}
for _node in ast.walk(tree):
    if isinstance(_node, ast.Import):
        for _alias in _node.names:
            if _alias.name == 'BASE_shared_host_cycle_common_v2':
                _alias.name = 'BASE_shared_host_MLP_cycle_common_v1'; _changes['common'] += 1
    elif isinstance(_node, ast.Constant) and _node.value == 'RESUMBASESHARED1':
        _node.value = _MLP_common.IDENT; _changes['identity'] += 1
    elif isinstance(_node, ast.BinOp) and ast.unparse(_node) == "LAB / 'adapters/BASE_shared_host_cycle_worker_v2.py'":
        _node.right.value = 'adapters/BASE_shared_host_MLP_cycle_worker_v1.py'; _changes['worker'] += 1
    elif isinstance(_node, ast.Assign) and len(_node.targets) == 1:
        _target = ast.unparse(_node.targets[0])
        if _target == 'EXECUTION_SOURCES':
            _node.value.elts.extend(ast.Constant(name) for name in (
                'orchestration/launch_BASE_shared_host_cycle_ROOT_v1.py',
                'orchestration/launch_BASE_shared_host_MLP_cycle_parent_v1.py',
                'adapters/BASE_shared_host_MLP_cycle_common_v1.py',
                'adapters/BASE_shared_host_MLP_cycle_worker_v1.py',
                'adapters/qat_bf16_recomputed_policy_v25_shared_host_mlp_cache_v1.py'))
            _changes['sources'] += 1
        elif _target == 'ENTRY_STARTED':
            _node.value = ast.Name(id='MLP_ENTRY_STARTED', ctx=ast.Load()); _changes['timer'] += 1
    elif isinstance(_node, ast.Tuple) and [n.value for n in _node.elts if isinstance(n, ast.Constant)] == ['packet', 'review']:
        _node.elts.extend(ast.Constant(name) for name in ('component-terminal', 'component-lease'))
        _changes['CLI'] += 1
if _changes != {'common': 2, 'worker': 1, 'identity': 2, 'sources': 1, 'timer': 1, 'CLI': 1}:
    raise RuntimeError('Only exact shared V2 successor boundaries may change: ' + str(_changes))
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())

_build = build
_review_gate = review_gate
include_reviewed_sources = _root_boundary.include_reviewed_sources


def build(identity):
    manifest, payloads = _build(identity)
    parser = argparse.ArgumentParser(add_help=False)
    for name in ('packet', 'component-terminal', 'component-lease'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args, _ = parser.parse_known_args()
    if args.packet:
        include_reviewed_sources(manifest, original.c.checked(args.packet, args.packet_sha))
    manifest['MLP_caller_source_review'] = _MLP_common.MLP_CALLER_REVIEW
    for proof in (_MLP_common.MLP_CALLER_PACKET, _MLP_common.MLP_CALLER_REVIEW):
        manifest['source_sha256'][str(Path(proof['path']).relative_to(ROOT))] = proof['sha256']
    for flag, field, filename in (('component_terminal', 'actual_MLP_component_terminal', 'root_actual_natural_terminal_component_v1.json'),
            ('component_lease', 'actual_MLP_component_lease_close', 'root_actual_exact_lease_closed_v1.json')):
        path, digest = getattr(args, flag), getattr(args, flag + '_sha')
        if (path is None) != (digest is None):
            raise ValueError('Actual component closure path/SHA must be paired')
        path = _MLP_common.COMPONENT / filename if path is None else path.resolve()
        manifest[field] = {'path': str(path), 'sha256': digest}
        if digest is not None:
            relative = str(path.relative_to(ROOT)); prior = manifest['source_sha256'].get(relative)
            if prior is not None and prior != digest:
                raise RuntimeError('Actual component proof conflicts with reviewed source pins')
            manifest['source_sha256'][relative] = digest
    return manifest, payloads


def review_gate(manifest):
    _review_gate(manifest)
    _MLP_common.mlp_runtime_gates(manifest)


if __name__ == '__main__':
    main()
