"""Bind unchanged original V6 export retirement checks to actual update4."""
import ast
import hashlib
from pathlib import Path

source = Path(__file__).with_name('root_close_actual_native_update2_v1.py')
if hashlib.sha256(source.read_bytes()).hexdigest() != '86c2503211ac4e268b01a32eb43c8f45f9291d9b3107e52567dc195a80f72e46':
    raise RuntimeError('Original export retirement source changed')
replacements = {
    'ROOT close of the completed original UPDATE2; never stops a live worker.':
        'ROOT close of the completed original UPDATE4; never stops a live worker.',
    'experiments/RESUMNATIVEK6UPDATE2': 'experiments/RESUMNATIVEK6UPDATE4',
    277469: 550241, 3279963: 6675819,
    '2168fbae5d7a47309449f0bc5f629967': '64e1e99d800b46e48c48d533c8a05d0c',
    'native-p1': 'native-p3', 'native-p2': 'native-p4',
    'RESUMNATIVEK6RESTOREV6P2': 'RESUMNATIVEK6RESTOREV6P4',
    9896: 9106, 61663: 60525, 12: 13,
    'future_completed_update2_close_only': 'future_completed_update4_close_only',
    'Exact originally launched UPDATE2 owner required': 'Exact originally launched UPDATE4 owner required',
    'Actual genuine second update required': 'Actual genuine fourth update required',
    'Original two fresh groups must be consumed exactly once': 'Original four fresh groups must be consumed exactly once',
    'Exact single active UPDATE2 lease required': 'Exact single active UPDATE4 lease required',
    'ROOT_actual_native_update2_natural_terminal_v1': 'ROOT_actual_native_update4_natural_terminal_v1',
    'state.native_update2_close_v1.tmp': 'state.native_update4_close_v1.tmp',
    'ROOT_actual_native_update2_export_phase_v1': 'ROOT_actual_native_update4_export_phase_v1',
    'actual_update2_export_closed': 'actual_update4_export_closed',
}
tree = ast.parse(source.read_text())
seen = {key: 0 for key in replacements}
counts, history = 0, 0
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)) and node.value in replacements:
        seen[node.value] += 1
        node.value = replacements[node.value]
    elif isinstance(node, ast.Constant) and node.value == 2 and node.lineno in (38, 111):
        node.value = 4
        counts += 1
    elif isinstance(node, ast.List) and len(node.elts) == 2 and all(isinstance(x, ast.Constant) for x in node.elts):
        if [x.value for x in node.elts] == [
            '36f3212c4ed74288059271970b895403b82f263d3899f4c4af38de691982dd01',
            '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe',
        ]:
            node.elts.extend(ast.Constant(digest) for digest in (
                'c8e5fe83591b03df75a5b7bd5a5fa7dc5f7c4622240f64825f49259aad8bfc92',
                '12b3ad1b746e40beb09f7ffdcd1f8f9ed7a0ddbcc15a0a4bcca79bd14a10a47b'))
            history += 1
if any(count != 1 for count in seen.values()) or (counts, history) != (2, 1):
    raise RuntimeError(f'Exact original export retirement boundaries required: {seen}, {counts}, {history}')
exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), globals())
