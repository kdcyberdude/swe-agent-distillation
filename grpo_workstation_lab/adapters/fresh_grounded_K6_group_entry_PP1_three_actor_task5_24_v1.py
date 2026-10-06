"""Three concurrent owner queues; retain all six original attempts and actions."""
import ast
import inspect
from types import FunctionType

import fresh_grounded_K6_group_entry_PP1_task5_24_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import PP1_three_actor_binding_v1 as multi

_original_agent_case = agent_case
_original_run_attempt = run_attempt


def agent_case(row, raw, index, segment, call, join):
    return {**_original_agent_case(row, raw, index, segment, call, join),
        'acting_actor_index': row['acting_actor_index'], 'acting_binding_sha256': row['acting_binding_sha256']}


def run_attempt(row, manifest, deadline):
    binding = multi.attempt_binding(manifest['actor_binding_bundle'], row['attempt_index'])
    c.require(row['acting_actor_index'] == multi.ASSIGNMENT[row['attempt_index']]
        and row['acting_binding_sha256'] == multi.binding_sha(binding), 'Attempt owner differs')
    result = _original_run_attempt(row, {**manifest, 'binding': binding}, deadline)
    result.update(acting_actor_index=row['acting_actor_index'], acting_binding_sha256=row['acting_binding_sha256'])
    return result


def run_queues(manifest, deadline):
    multi.validate_bundle(manifest['actor_binding_bundle'])
    c.require(manifest['parallel_attempts'] == 3 and len(manifest['episodes']) == 6
        and [row['attempt_index'] for row in manifest['episodes']] == list(range(6)), 'Exact three disjoint queues required')
    def queue(actor_index):
        return [run_attempt(manifest['episodes'][index], manifest, deadline)
            for index in range(6) if multi.ASSIGNMENT[index] == actor_index]
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = [result for queue_results in pool.map(queue, range(3)) for result in queue_results]
    return sorted(results, key=lambda row: row['rollout_index'])


_tree = ast.parse(inspect.getsource(source.main))
_counts = {'binding': 0, 'queue': 0, 'policy': 0, 'bundle': 0}
for node in ast.walk(_tree):
    if isinstance(node, ast.Expr) and ast.unparse(node) == "c.validate_binding(manifest['binding'])":
        node.value = ast.parse("multi.validate_bundle(manifest['actor_binding_bundle'])", mode='eval').body; _counts['binding'] += 1
    if isinstance(node, ast.With) and ast.unparse(node.items[0].context_expr) == "ThreadPoolExecutor(max_workers=manifest['parallel_attempts'])":
        node.items[0].context_expr = ast.parse('nullcontext()', mode='eval').body
        node.body = ast.parse('results = run_queues(manifest, deadline)').body; _counts['queue'] += 1
    if isinstance(node, ast.Subscript) and ast.unparse(node) == "manifest['binding']['policy']['version']":
        node.value = ast.parse("manifest['actor_binding_bundle']['actors'][0]['policy']", mode='eval').body; _counts['policy'] += 1
    if isinstance(node, ast.Dict) and any(isinstance(key, ast.Constant) and key.value == 'planned_rollouts' for key in node.keys):
        node.keys.append(ast.Constant('actor_binding_bundle'))
        node.values.append(ast.parse("manifest['actor_binding_bundle']", mode='eval').body); _counts['bundle'] += 1
c.require(_counts == {'binding': 1, 'queue': 1, 'policy': 1, 'bundle': 1}, 'Exact original K6 assembly boundaries required')
from contextlib import nullcontext
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
