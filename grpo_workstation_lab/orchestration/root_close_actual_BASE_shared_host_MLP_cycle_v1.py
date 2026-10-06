"""Fixed ROOT closure successor; default is CPU preparation without resources."""
import argparse
import ast
import hashlib
import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
CORE = LAB / 'orchestration/root_close_actual_BASE_shared_host_cycle_v1.py'
CORE_SHA256 = 'bb2bd89646174b97d21e26bbb6f91fa15bce972de3a58d80452280f89d39edce'
OUT = LAB / 'experiments/RESUMBASESHAREDMLP1'
OWNER = (627486, 7449321, '68492209e0a5422fb04d952eb65c992e')
INITIAL_PINS = {
    'manifest.json': '60f2472784dd84460fdb353edaaeb6ce45de382a9a5e6d2236147e0b27947534',
    'parent_owned_v1.json': '2e5ee3d8aee45e4a6305e98de03261310debbe8971a988a4d2c40d8445872cf1',
}
REPLACEMENTS = {
    'experiments/RESUMBASESHARED1': 'experiments/RESUMBASESHAREDMLP1',
    474935: OWNER[0], 5898448: OWNER[1],
    'a334c8a8bcc541b8bd5eb4697f9473e4': OWNER[2],
    'shared_host_dense_prepared': 'shared_host_dense_prepared_lazy_MLP',
    'root_actual_natural_terminal_before_p3_serving_v1.json':
        'root_actual_natural_terminal_before_original_update5_v1.json',
    'ROOT_actual_BASE_shared_host_cycle_natural_terminal_v1':
        'ROOT_actual_BASE_shared_host_MLP_cycle_natural_terminal_v1',
    'state.BASE_shared_host_close_v1.tmp': 'state.BASE_shared_host_MLP_close_v1.tmp',
    'ROOT_actual_BASE_shared_host_exact_lease_closed_v1':
        'ROOT_actual_BASE_shared_host_MLP_exact_lease_closed_v1',
    'actual_shared_host_owner_naturally_closed': 'actual_shared_host_MLP_owner_naturally_closed',
}


def prepared_tree():
    raw = CORE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != CORE_SHA256:
        raise RuntimeError('Unchanged working closure core SHA required')
    tree = ast.parse(raw)
    counts = dict.fromkeys(REPLACEMENTS, 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value in REPLACEMENTS:
            counts[node.value] += 1
            node.value = REPLACEMENTS[node.value]
    if any(value != 1 for value in counts.values()):
        raise RuntimeError('Only the ten exact owner/namespace/tag constants may change')
    guards = [node for node in tree.body if isinstance(node, ast.If)
        and ast.unparse(node.test) == "__name__ == '__main__'"]
    if len(guards) != 1 or ast.unparse(guards[0].body[0]) != 'main()':
        raise RuntimeError('Exact original automatic dispatch required')
    tree.body.remove(guards[0])
    return ast.fix_missing_locations(tree)


def main(execute=False):
    tree = prepared_tree()
    if not execute:
        result = {'status': 'ROOT_exact_owner_closure_CPU_ready', 'id': OUT.name,
            'expected_owner': list(OWNER), 'core_sha256': CORE_SHA256,
            'runtime_actions': 0, 'closure_or_qualification_claimed': False}
        print(json.dumps(result)); return result
    for name, digest in INITIAL_PINS.items():
        if hashlib.sha256((OUT / name).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Immutable actual launch identity changed: ' + name)
    namespace = {'__file__': __file__, '__name__': 'ROOT_fixed_MLP_closure_core'}
    exec(compile(tree, __file__, 'exec'), namespace)
    namespace['main']()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
