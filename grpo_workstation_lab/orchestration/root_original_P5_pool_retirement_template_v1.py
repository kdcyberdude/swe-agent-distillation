"""Source-only future P5 pool retirement; no service modules are imported."""
import ast
import hashlib
import json
from pathlib import Path

LAB = Path(__file__).resolve().parents[1]
ORIGINAL = LAB / 'orchestration/root_close_actual_PP1_p1_pool_v1.py'
ORIGINAL_SHA = '40e13a8812d5f15e7885501134a78839ef0ffccdf29c8f7b9c9aa2ab8da5c404'
EPOCHS = {
    'RESUMHEADPP1P5A': (703498, 8500308, '620a71091d0743639e8ba6c080d1b891'),
    'RESUMHEADPP1P5B': (702975, 8500140, '1600d3c0b4654853b6179d07a758ba40'),
    'RESUMHEADPP1P5C': (702492, 8499965, '8868085936f545319916c95bf103bd37'),
    'RESUMFROZENP6': (701002, 8499639, '318be951924e4ecc8a33452c19a2ec55')}
REPLACEMENTS = {'RESUMHEADPP1P1A': 'RESUMHEADPP1P5A', 'RESUMHEADPP1P1B': 'RESUMHEADPP1P5B',
    'RESUMHEADPP1P1C': 'RESUMHEADPP1P5C', 'RESUMFROZENP2': 'RESUMFROZENP6',
    'root_actual_terminal_before_COMMON_cache_control_v1': 'root_actual_terminal_before_final_native_group6_v1',
    'root_actual_terminal_before_COMMON_cache_control_v1.json': 'root_actual_terminal_before_final_native_group6_v1.json',
    'state.PP1_p1_pool_close_v1.tmp': 'state.PP1_p5_pool_close_v1.tmp',
    'exact_owned_PP1_p1_pool_closed': 'exact_owned_PP1_p5_pool_closed'}


def source_template():
    if hashlib.sha256(ORIGINAL.read_bytes()).hexdigest() != ORIGINAL_SHA:
        raise RuntimeError('Exact original retirement source required')
    tree = ast.parse(ORIGINAL.read_text()); seen = dict.fromkeys(REPLACEMENTS, 0)
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and type(node.value) is str and node.value in REPLACEMENTS:
            seen[node.value] += 1; node.value = REPLACEMENTS[node.value]
    if seen != dict.fromkeys(REPLACEMENTS, 1): raise RuntimeError('Exact original replacement counts required')
    identities = next(node for node in tree.body if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == 'identities')
    if identities.value.elts[0].value != 'FRESHHEADPP1THREEFASTAPI5ITER2B':
        raise RuntimeError('Exact original collector identity boundary required')
    identities.value.elts[0] = ast.Name('PENDING_ACTUAL_GROUP6_ID', ast.Load())
    before_ops = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == '(ops, records)')
    tree.body[before_ops:before_ops] = ast.parse("result = json.loads((group / 'result.json').read_text())\n"
        "if (result['status'], result['iteration'], result['terminal_attempts'], result['retry_count']) != ('complete_capture', 6, 6, 0):\n"
        "    raise RuntimeError('Complete prescribed sixth group required before pool retirement')\n"
        "if [row['seed'] for row in result['episodes']] != list(range(2026100530, 2026100536)):\n"
        "    raise RuntimeError('Exact prescribed sixth-group seeds required')\n"
        "EXPECTED_POOL_EPOCHS = {PENDING_ACTUAL_GROUP6_ID: (PENDING_ACTUAL_GROUP6_PID, PENDING_ACTUAL_GROUP6_START, "
        "PENDING_ACTUAL_GROUP6_INVOCATION), **" + repr(EPOCHS) + "}\n").body
    loop = next(node for node in tree.body if isinstance(node, ast.For) and ast.unparse(node.target) == 'identity')
    boundary = next(i for i, node in enumerate(loop.body) if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == 'properties')
    loop.body[boundary:boundary] = ast.parse("if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != EXPECTED_POOL_EPOCHS[identity]:\n"
        "    raise RuntimeError('Exact originally launched group6/P5 pool owner required')\n").body
    return ast.unparse(ast.fix_missing_locations(tree)) + '\n'


if __name__ == '__main__':
    source = source_template(); compile(source, '<UNEXECUTED_SOURCE_ONLY>', 'exec')
    print(json.dumps({'CPU_source_only': True, 'closure_imported_or_executed': False,
        'known_pool_epochs': EPOCHS, 'collector_epoch_and_ID_pending': True}))
