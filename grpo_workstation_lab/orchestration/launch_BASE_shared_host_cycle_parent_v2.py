"""Bind the preserved parent to the cache-global fix and final memory budget."""
import time
V2_ENTRY_STARTED = time.monotonic_ns()
import ast
import hashlib
from pathlib import Path

source = Path(__file__).with_name('launch_BASE_shared_host_cycle_parent_v1.py')
packet_path = source.parents[1] / 'reports/BASE_shared_host_cycle_parent_v1_CPU_candidate.json'
if hashlib.sha256(packet_path.read_bytes()).hexdigest() != '748509f995c045c27ab78890450bc9dfdfad8701fb784056aa08f78d242c9aac':
    raise RuntimeError('Original parent CPU packet changed')
import json
packet = json.loads(packet_path.read_text())
relative = str(source.relative_to(source.parents[2]))
if hashlib.sha256(source.read_bytes()).hexdigest() != packet['source_sha256'][relative]:
    raise RuntimeError('Preserved parent source changed')


def accepted_final_memory(owner):
    row = original.actual_memory(owner)
    expected = str(Path('/sys/fs/cgroup') / owner['control_group'].lstrip('/'))
    if not (row['cgroup'] == expected and row['max_bytes'] == 192 * 2**30
            and 0 <= row['current_bytes'] <= row['peak_bytes'] <= 160 * 2**30):
        raise RuntimeError('Final actual whole-owner memory exceeds accepted160GiB/exact192GiB maximum')
    return row


tree = ast.parse(source.read_text())
changes = {'common': 0, 'worker': 0, 'sources': 0, 'memory': 0, 'timer': 0}
for node in ast.walk(tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'BASE_shared_host_cycle_common_v1':
                alias.name = 'BASE_shared_host_cycle_common_v2'; changes['common'] += 1
    elif isinstance(node, ast.BinOp) and ast.unparse(node) == "LAB / 'adapters/BASE_shared_host_cycle_worker_v1.py'":
        node.right.value = 'adapters/BASE_shared_host_cycle_worker_v2.py'; changes['worker'] += 1
    elif isinstance(node, ast.Assign) and len(node.targets) == 1:
        target = ast.unparse(node.targets[0])
        if target == 'EXECUTION_SOURCES':
            node.value.elts.extend(ast.Constant(name) for name in (
                'orchestration/launch_BASE_shared_host_cycle_parent_v2.py',
                'adapters/BASE_shared_host_cycle_common_v2.py',
                'adapters/BASE_shared_host_cycle_worker_v2.py'))
            changes['sources'] += 1
        elif target == 'memory' and ast.unparse(node.value) == 'original.actual_memory(owner)':
            node.value.func = ast.Name(id='accepted_final_memory', ctx=ast.Load()); changes['memory'] += 1
        elif target == 'ENTRY_STARTED':
            node.value = ast.Name(id='V2_ENTRY_STARTED', ctx=ast.Load()); changes['timer'] += 1
if changes != {'common': 2, 'worker': 1, 'sources': 1, 'memory': 1, 'timer': 1}:
    raise RuntimeError('Only exact reviewed parent boundaries may change: ' + str(changes))
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
