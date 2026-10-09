"""Private GPU5/current-boot authority seam; original PP1/native math retained."""
import ast
import hashlib
from pathlib import Path

ORIGINAL_PATH = Path(__file__).with_name('grpo31_current_diagnostic_v1.py')
ORIGINAL_SHA = '3fb2c9d332eac0c47f7c78d6762d558cb6f344298e88ff4beb7bb02c3f746a2a'
raw = ORIGINAL_PATH.read_bytes()
if hashlib.sha256(raw).hexdigest() != ORIGINAL_SHA:
    raise ValueError('Frozen diagnostic authority changed')
_tree = ast.parse(raw)
_constants = {
    'single5090_current31b_diagnostic_actor_v1': 'single5090_current31b_gpu5_actor_resume_20261008',
    'grpo31_current_serving_diagnostic_v1': 'grpo31_gpu5_actor_resume_20261008',
    'grpo31-current-serving-diagnostic-v1-plan.json': 'grpo31-actor-gpu5-resume-20261008-source-packet-v1.json',
    'grpo31_current_serving_diagnostic_plan_v1': 'grpo31_gpu5_actor_source_packet_v1',
    4500: 840,
}
SEAMS = {str(key): 0 for key in _constants}
for node in ast.walk(_tree):
    if isinstance(node, ast.Constant) and node.value in _constants:
        SEAMS[str(node.value)] += 1
        node.value = _constants[node.value]
_edits = {
    'preflight': {"indices = [0] if role == 'actor' else [2, 3, 4]": "indices = [5] if role == 'actor' else [2, 3, 4]"},
    'install_numeric': {"GPU=0": "GPU=5"},
    'balanced_gate': {"r['physical_gpu_index'] == 0": "r['physical_gpu_index'] == 5"},
}
for index, node in enumerate(_tree.body):
    if isinstance(node, ast.FunctionDef) and node.name in _edits:
        text = ast.unparse(node)
        for old, new in _edits[node.name].items():
            if text.count(old) != 1:
                raise ValueError('Exact physical mapping seam changed: ' + old)
            text = text.replace(old, new, 1)
            SEAMS[node.name + ':' + old] = 1
        _tree.body[index] = ast.parse(text).body[0]
if any(count != 1 for count in SEAMS.values()) or len(SEAMS) != 8:
    raise ValueError('Exact authority/resource seams changed')
exec(compile(ast.fix_missing_locations(_tree), str(ORIGINAL_PATH), 'exec'), globals())
_preflight = preflight


def preflight(path, role=None, runtime=False):
    value = _preflight(path, role, runtime)
    require(value['diagnostic_role'] == 'actor'
        and value['resource_request']['timeout_stop_seconds'] == 20,
        'GPU5 actor-only authority and owned stop bound')
    return value
