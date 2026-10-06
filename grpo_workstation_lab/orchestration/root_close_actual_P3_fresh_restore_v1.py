"""Bind original fresh-restore closure to the actual third export and owner."""
import ast
import hashlib
from pathlib import Path

source = Path(__file__).with_name('root_close_actual_P2_fresh_restore_v1.py')
if hashlib.sha256(source.read_bytes()).hexdigest() != '43ff9ba1cc9bdd6ad65b21eb21b72b4c19a34ebb9c913243a10a05fa6b40d684':
    raise RuntimeError('Original fresh-restore retirement source changed')
replacements = {
    'experiments/RESUMNATIVEK6RESTOREV6P2': 'experiments/RESUMNATIVEK6RESTOREV6P3',
    311405: 468526, 3786754: 5807475,
    '83100206ee664a7a8b2401b2e66eca00': 'f36e38652f714d288debfe111ea49c2d',
    'eaa8cc86b113fa24361a135ca497edc3091a92e1312e79d12c5c0887a3ad462c':
        '718054592900dd1fa242da09b3ec7b5e34fa49e1035aea282e5a3ba0c21782a3',
    1566: 1490, 264: 188,
    '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe':
        'c8e5fe83591b03df75a5b7bd5a5fa7dc5f7c4622240f64825f49259aad8bfc92',
    'ROOT_actual_P2_fresh_restore_natural_terminal_v1': 'ROOT_actual_P3_fresh_restore_natural_terminal_v1',
    'state.P2_restore_close_v1.tmp': 'state.P3_restore_close_v1.tmp',
    'reports/actual_second_native_update_export_fresh_resume_v1.json':
        'reports/actual_third_native_update_export_fresh_resume_v1.json',
    'ROOT_actual_second_native_update_export_fresh_resume_v1':
        'ROOT_actual_third_native_update_export_fresh_resume_v1',
    'experiments/RESUMNATIVEK6UPDATE2/updated': 'experiments/RESUMNATIVEK6UPDATE3/updated',
    'experiments/RESUMNATIVEK6UPDATE2/root_actual_complete_update_export_v1.json':
        'experiments/RESUMNATIVEK6UPDATE3/root_actual_complete_update_export_v1.json',
    'native-p2': 'native-p3',
    'serving_p2_native_sync_pending': 'serving_p3_native_sync_pending',
    'actual_second_update_and_fresh_resume_pass': 'actual_third_update_and_fresh_resume_pass',
}
tree = ast.parse(source.read_text()); seen = {key: 0 for key in replacements}
counts = {'update_count': 0, 'AdamW_step': 0, 'remaining': 0}
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and type(node.value) in (str, int) and node.value in replacements:
        seen[node.value] += 1; node.value = replacements[node.value]
    elif isinstance(node, ast.Constant) and type(node.value) is int and node.value == 2 and node.lineno in (40, 97, 108):
        node.value = 3; counts['update_count'] += 1
    elif isinstance(node, ast.Constant) and type(node.value) is float and node.value == 2.0:
        node.value = 3.0; counts['AdamW_step'] += 1
    elif isinstance(node, ast.Constant) and node.value == 4 and node.lineno == 106:
        node.value = 3; counts['remaining'] += 1
expected = {key: 2 if key in (1566, 264) else 1 for key in replacements}
if seen != expected or counts != {'update_count': 5, 'AdamW_step': 1, 'remaining': 1}:
    raise RuntimeError('Exact original actual-owner/export/count boundaries required: ' + str((seen, counts)))
exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), globals())
