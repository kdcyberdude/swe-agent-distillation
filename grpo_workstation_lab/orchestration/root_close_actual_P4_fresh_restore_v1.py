"""ROOT fixed-literal original fourth fresh-restore closure; materialize after actual launch/export."""
import ast
import hashlib
from pathlib import Path

source = Path(__file__).with_name('root_close_actual_P2_fresh_restore_v1.py')
if hashlib.sha256(source.read_bytes()).hexdigest() != '43ff9ba1cc9bdd6ad65b21eb21b72b4c19a34ebb9c913243a10a05fa6b40d684':
    raise RuntimeError('Original fresh-restore retirement source changed')
replacements = {
    'experiments/RESUMNATIVEK6RESTOREV6P2': 'experiments/RESUMNATIVEK6RESTOREV6P4',
    311405: 585920, 3786754: 7165738,
    '83100206ee664a7a8b2401b2e66eca00': 'e546ca7efd8942bf8304880304fe8e85',
    'eaa8cc86b113fa24361a135ca497edc3091a92e1312e79d12c5c0887a3ad462c':
        '42b68a3436c33f272c0c0503c782c65d3b221a01734ef27a70ad44c3053cdbad',
    1566: 1590, 264: 288,
    '7015d914e6a9c145c3510bec0c3bf5d0a93128117c6c95d95571f110e17fccfe':
        '12b3ad1b746e40beb09f7ffdcd1f8f9ed7a0ddbcc15a0a4bcca79bd14a10a47b',
    'ROOT_actual_P2_fresh_restore_natural_terminal_v1': 'ROOT_actual_P4_fresh_restore_natural_terminal_v1',
    'state.P2_restore_close_v1.tmp': 'state.P4_restore_close_v1.tmp',
    'reports/actual_second_native_update_export_fresh_resume_v1.json':
        'reports/actual_fourth_native_update_export_fresh_resume_v1.json',
    'ROOT_actual_second_native_update_export_fresh_resume_v1':
        'ROOT_actual_fourth_native_update_export_fresh_resume_v1',
    'experiments/RESUMNATIVEK6UPDATE2/updated': 'experiments/RESUMNATIVEK6UPDATE4/updated',
    'experiments/RESUMNATIVEK6UPDATE2/root_actual_complete_update_export_v1.json':
        'experiments/RESUMNATIVEK6UPDATE4/root_actual_complete_update_export_v1.json',
    'native-p2': 'native-p4',
    'serving_p2_native_sync_pending': 'serving_p4_native_sync_pending',
    'actual_second_update_and_fresh_resume_pass': 'actual_fourth_update_and_fresh_resume_pass',
}
tree = ast.parse(source.read_text()); seen = {key: 0 for key in replacements}
counts = {'update_count': 0, 'AdamW_step': 0, 'remaining': 0}
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and type(node.value) in (str, int) and node.value in replacements:
        seen[node.value] += 1; node.value = replacements[node.value]
    elif isinstance(node, ast.Constant) and type(node.value) is int and node.value == 2 and node.lineno in (40, 97, 108):
        node.value = 4; counts['update_count'] += 1
    elif isinstance(node, ast.Constant) and type(node.value) is float and node.value == 2.0:
        node.value = 4.0; counts['AdamW_step'] += 1
    elif isinstance(node, ast.Constant) and node.value == 4 and node.lineno == 106:
        node.value = 2; counts['remaining'] += 1
expected = {key: 2 if key in (1566, 264) else 1 for key in replacements}
if seen != expected or counts != {'update_count': 5, 'AdamW_step': 1, 'remaining': 1}:
    raise RuntimeError('Exact original actual-owner/export/count boundaries required: ' + str((seen, counts)))
# The inherited closure body remains exact. Only its automatic script dispatch
# is suppressed so this fixed successor defaults to a read-free dry report.
_entry = tree.body.pop()
if not (isinstance(_entry, ast.If) and ast.unparse(_entry.test) == "__name__ == '__main__'"
        and len(_entry.body) == 1 and ast.unparse(_entry.body[0]) == 'main()' and not _entry.orelse):
    raise RuntimeError('Only exact original automatic main dispatch may be suppressed')
exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), globals())


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        main()
    else:
        print(json.dumps({'CPU_dry_only': True, 'fixed_restore_id': OUT.name,
            'fixed_original_owner': [replacements[311405], replacements[3786754],
                replacements['83100206ee664a7a8b2401b2e66eca00']],
            'adapter_tensor_sha256': replacements['eaa8cc86b113fa24361a135ca497edc3091a92e1312e79d12c5c0887a3ad462c'],
            'actual_fresh_resume_qualified': False, 'GPU_actions': 0, 'resource_actions': 0,
            'service_actions': 0, 'campaign_counter_mutations': 0}))

