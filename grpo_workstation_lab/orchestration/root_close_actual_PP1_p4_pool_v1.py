"""Future ROOT exact P4 pool retirement after prescribed fifth group and strict gate."""
import ast
import hashlib
import json
from pathlib import Path

source = Path(__file__).with_name('root_close_actual_PP1_p1_pool_v1.py')
if hashlib.sha256(source.read_bytes()).hexdigest() != '40e13a8812d5f15e7885501134a78839ef0ffccdf29c8f7b9c9aa2ab8da5c404':
    raise RuntimeError('Original exact owner retirement source changed')
group = Path(__file__).resolve().parents[1] / 'experiments/FRESHHEADPP1THREEFASTAPI5ITER5'
result = json.loads((group / 'result.json').read_text())
if (result['status'], result['iteration'], result['terminal_attempts'], result['retry_count']) != ('complete_capture', 5, 6, 0):
    raise RuntimeError('Original complete prescribed fifth group required')
if [row['seed'] for row in result['episodes']] != list(range(2026100520, 2026100526)):
    raise RuntimeError('Original prescribed fifth-group six seeds required')
replacements = {
    'FRESHHEADPP1THREEFASTAPI5ITER2B': 'FRESHHEADPP1THREEFASTAPI5ITER5',
    'RESUMHEADPP1P1A': 'RESUMHEADPP1P4A', 'RESUMHEADPP1P1B': 'RESUMHEADPP1P4B',
    'RESUMHEADPP1P1C': 'RESUMHEADPP1P4C', 'RESUMFROZENP2': 'RESUMFROZENP5',
    'root_actual_terminal_before_COMMON_cache_control_v1': 'root_actual_terminal_before_native_update5_v1',
    'root_actual_terminal_before_COMMON_cache_control_v1.json': 'root_actual_terminal_before_native_update5_v1.json',
    'state.PP1_p1_pool_close_v1.tmp': 'state.PP1_p4_pool_close_v1.tmp',
    'exact_owned_PP1_p1_pool_closed': 'exact_owned_PP1_p4_pool_closed',
}
tree = ast.parse(source.read_text())
seen = {key: 0 for key in replacements}
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in replacements:
        seen[node.value] += 1
        node.value = replacements[node.value]
if any(count != 1 for count in seen.values()):
    raise RuntimeError(f'Exact original retirement bindings required: {seen}')
exec(compile(ast.fix_missing_locations(tree), str(source), 'exec'), globals())
