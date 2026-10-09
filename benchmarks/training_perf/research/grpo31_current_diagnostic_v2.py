"""Private V1 diagnostic seam: actor-only, explicit shorter diagnostic deadline."""
import ast
import hashlib
from pathlib import Path

ORIGINAL_PATH = Path(__file__).with_name('grpo31_current_diagnostic_v1.py')
ORIGINAL_SHA = '3fb2c9d332eac0c47f7c78d6762d558cb6f344298e88ff4beb7bb02c3f746a2a'
raw = ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Immutable diagnostic V1 changed')
_tree = ast.parse(raw)
_replacements = {
    'single5090_current31b_diagnostic_actor_v1': 'single5090_current31b_diagnostic_actor_v2',
    'grpo31_current_serving_diagnostic_v1': 'grpo31_current_serving_diagnostic_v2',
    'grpo31-current-serving-diagnostic-v1-plan.json': 'grpo31-current-actor-900s-v2-plan.json',
    'grpo31_current_serving_diagnostic_plan_v1': 'grpo31_current_serving_diagnostic_plan_v2',
    4500: 840,
}
SEMANTIC_SEAMS = {str(key): 0 for key in _replacements}
for _node in ast.walk(_tree):
    if isinstance(_node, ast.Constant) and _node.value in _replacements:
        SEMANTIC_SEAMS[str(_node.value)] += 1
        _node.value = _replacements[_node.value]
if any(count != 1 for count in SEMANTIC_SEAMS.values()):
    raise ValueError('Exact V1 authority/timeout seams changed')
exec(compile(ast.fix_missing_locations(_tree), str(ORIGINAL_PATH), 'exec'), globals())
_preflight = preflight


def preflight(path, role=None, runtime=False):
    m = _preflight(path, role, runtime)
    require(m['diagnostic_role'] == 'actor', 'V2 is actor-only; PP3 is a later admission')
    require(m['resource_request']['timeout_stop_seconds'] == 20, 'Owned service stop bound')
    return m
