"""CPU source templates only: actual UPDATE5/P5 owners and adapter are pending.

Never import or execute the original closure cores. ROOT must freeze real owner
and tensor identities into a later concrete helper before any closure execution.
"""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
FIXED = {
    'root_close_actual_native_update4_v1.py': 'f9b2692d7f90149d3170bdaa3f9ae02a1413d8136e93ee1e07679e8d2807cd88',
    'root_close_actual_P4_fresh_restore_v1.py': '1e2257b5920896b4c92acc41a5178b9fdca1407461921bc32457deeb39f9f588',
    'root_close_actual_native_update2_v1.py': '86c2503211ac4e268b01a32eb43c8f45f9291d9b3107e52567dc195a80f72e46',
    'root_close_actual_P2_fresh_restore_v1.py': '43ff9ba1cc9bdd6ad65b21eb21b72b4c19a34ebb9c913243a10a05fa6b40d684',
}
GROUP_SHA = '7915dc29b6a4bfff31aa2e4d42e7782861f341aa9f423fda02819a19d099f992'
REAL_COUNTS = (24, 24, 23, 23, 23, 23)
HISTORY = ('36f3212c4ed74288059271970b895403b82f263d3899f4c4af38de691982dd01',
    '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe',
    'c8e5fe83591b03df75a5b7bd5a5fa7dc5f7c4622240f64825f49259aad8bfc92',
    '12b3ad1b746e40beb09f7ffdcd1f8f9ed7a0ddbcc15a0a4bcca79bd14a10a47b', GROUP_SHA)


def source(name):
    path = HERE / name
    if hashlib.sha256(path.read_bytes()).hexdigest() != FIXED[name]:
        raise RuntimeError('Exact original closure source required: ' + name)
    return ast.parse(path.read_text())


def literal_replacements(name):
    return ast.literal_eval(next(node.value for node in source(name).body if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'replacements'))


def update5_tree():
    replacements = literal_replacements('root_close_actual_native_update4_v1.py')
    replacements = {key: value.replace('UPDATE4', 'UPDATE5').replace('update4', 'update5')
        .replace('fourth', 'fifth').replace('four fresh', 'five fresh').replace('RESTOREV6P4', 'RESTOREV6P5')
        if isinstance(value, str) else value for key, value in replacements.items()}
    replacements.update({277469: ast.Name('PENDING_ACTUAL_UPDATE5_PID', ast.Load()),
        3279963: ast.Name('PENDING_ACTUAL_UPDATE5_START', ast.Load()),
        '2168fbae5d7a47309449f0bc5f629967': ast.Name('PENDING_ACTUAL_UPDATE5_INVOCATION', ast.Load()),
        'native-p1': 'native-p4', 'native-p2': 'native-p5', 9896: 8534, 61663: 48238, 12: 12, 144: 140})
    tree = source('root_close_actual_native_update2_v1.py'); counts = history = guard = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) in (str, int) and node.value in replacements:
            value = replacements[node.value]
            if isinstance(value, ast.Name): node.__class__ = ast.Name; node.id = value.id; node.ctx = ast.Load(); del node.value
            else: node.value = value
        elif isinstance(node, ast.Constant) and node.value == 2 and node.lineno in (38, 111):
            node.value = 5; counts += 1
        elif isinstance(node, ast.List) and len(node.elts) == 2 and all(isinstance(x, ast.Constant) for x in node.elts):
            if tuple(x.value for x in node.elts) == HISTORY[:2]:
                node.elts.extend(ast.Constant(value) for value in HISTORY[2:]); history += 1
        elif isinstance(node, ast.Compare) and ast.unparse(node) == "row['rounds'] == row['real_segments'] == len(row['losses']) == 24":
            changed = ast.parse("row['rounds'] == 24 and row['real_segments'] == len(row['losses']) == (24,24,23,23,23,23)[int(rank)]", mode='eval').body
            node.__class__ = ast.BoolOp; node.op = changed.op; node.values = changed.values
            for name in ('left', 'ops', 'comparators'): delattr(node, name)
            guard += 1
    if (counts, history, guard) != (2, 1, 1): raise RuntimeError('Exact update count/history/report boundaries required')
    return ast.fix_missing_locations(tree)


def P5_restore_tree():
    replacements = literal_replacements('root_close_actual_P4_fresh_restore_v1.py')
    replacements = {key: value.replace('RESTOREV6P4', 'RESTOREV6P5').replace('UPDATE4', 'UPDATE5')
        .replace('P4_', 'P5_').replace('fourth', 'fifth').replace('p4', 'p5')
        if isinstance(value, str) else value for key, value in replacements.items()}
    replacements.update({311405: ast.Name('PENDING_ACTUAL_P5_PID', ast.Load()),
        3786754: ast.Name('PENDING_ACTUAL_P5_START', ast.Load()),
        '83100206ee664a7a8b2401b2e66eca00': ast.Name('PENDING_ACTUAL_P5_INVOCATION', ast.Load()),
        'eaa8cc86b113fa24361a135ca497edc3091a92e1312e79d12c5c0887a3ad462c': ast.Name('PENDING_ACTUAL_P5_ADAPTER_SHA', ast.Load()),
        1566: 1597, 264: 295,
        '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe': GROUP_SHA})
    tree = source('root_close_actual_P2_fresh_restore_v1.py'); counts = step = remaining = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) in (str, int) and node.value in replacements:
            value = replacements[node.value]
            if isinstance(value, ast.Name): node.__class__ = ast.Name; node.id = value.id; node.ctx = ast.Load(); del node.value
            else: node.value = value
        elif isinstance(node, ast.Constant) and type(node.value) is int and node.value == 2 and node.lineno in (40, 97, 108):
            node.value = 5; counts += 1
        elif isinstance(node, ast.Constant) and type(node.value) is float and node.value == 2.0:
            node.value = 5.0; step += 1
        elif isinstance(node, ast.Constant) and node.value == 4 and node.lineno == 106:
            node.value = 1; remaining += 1
    if (counts, step, remaining) != (5, 1, 1): raise RuntimeError('Exact fresh-state count boundaries required')
    entry = tree.body.pop()
    if not (isinstance(entry, ast.If) and ast.unparse(entry.test) == "__name__ == '__main__'"
            and ast.unparse(entry.body[0]) == 'main()'): raise RuntimeError('Exact original main dispatch required')
    tree.body.extend(ast.parse("if __name__ == '__main__':\n import argparse\n parser=argparse.ArgumentParser()\n parser.add_argument('--execute',action='store_true')\n if parser.parse_args().execute: main()\n else: print(json.dumps({'CPU_dry_only':True,'actual_owner_and_adapter_required':True,'resource_actions':0}))").body)
    return ast.fix_missing_locations(tree)


if __name__ == '__main__':
    update, restore = update5_tree(), P5_restore_tree()
    compile(update, '<UPDATE5_SOURCE_TEMPLATE_ONLY>', 'exec'); compile(restore, '<P5_SOURCE_TEMPLATE_ONLY>', 'exec')
    print(json.dumps({'CPU_source_templates_only': True, 'rounds': 24, 'rank_real_loss_counts': REAL_COUNTS,
        'rank_dummy_counts': [0,0,1,1,1,1], 'all_real_calls': 140, 'actions': 48238, 'intervals': 12,
        'first_call_tokens_actions': [1597,295], 'updates_after_genuine_Step': 5, 'owners_and_P5_tensor_pending': True,
        'closure_executions': 0, 'GPU_or_resource_actions': 0}))
