"""Original persistent lease checks; three Docker slots only for this exact source."""
import ast
import inspect
from types import FunctionType

import lease_run_parallel_v1 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound


def three_slot_admission(manifest):
    import PP1_three_actor_K6_gate_v1 as gate
    gate.proof.require(manifest['kind'] == 'fresh_grounded_PP1_three_actor_K6_parent_v1'
        and manifest['parallel_attempts'] == 3 and manifest['resource_request']['docker_slots'] == 3
        and manifest['resource_request']['host_ram_peak_gib_estimate'] == 28
        and manifest['resource_request']['cpu_threads'] == 8
        and manifest['resource_request']['physical_gpu_indices'] == [] and manifest['resource_request']['host_ram_reserve_gib'] == 0,
        'Three slots are limited to the explicit qualified three-owner collector')
    gate.launch_review(manifest['independent_launch_review'])
    gate.actual_capacity_bundle(manifest['actor_binding_bundle'])
    packet = gate.proof.load(gate.PACKET)
    gate.proof.require(all(manifest['source_sha256'].get(path) == digest for path, digest in packet['source_sha256'].items()), 'Exact reviewed three-slot source required')


_tree = ast.parse(inspect.getsource(source.launch))
_counts = {'docker': 0, 'cpu': 0, 'ram': 0, 'admission': 0}
for node in ast.walk(_tree):
    if isinstance(node, ast.Compare) and ast.unparse(node) == "reserved_docker + req['docker_slots'] > 2":
        node.comparators[0] = ast.Constant(3); _counts['docker'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == "reserved_cpu + req['cpu_threads'] > (os.cpu_count() or 1)":
        node.comparators[0] = ast.parse('min(48, os.cpu_count() or 1)', mode='eval').body; _counts['cpu'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node).startswith("reserved_ram + req['host_ram_peak_gib_estimate'] + req['host_ram_reserve_gib'] >"):
        node.comparators[0] = ast.parse('min(220, mem_total_gib - 32)', mode='eval').body; _counts['ram'] += 1
    if isinstance(node, ast.Constant) and node.value == 'Parallel task Docker concurrency is capped at two':
        node.value = 'Qualified three-owner Docker concurrency exceeds three'
for index, node in enumerate(_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('argv = systemd_command('):
        _tree.body[0].body.insert(index, ast.parse('three_slot_admission(manifest)').body[0]); _counts['admission'] += 1; break
assert _counts == {'docker': 1, 'cpu': 1, 'ram': 1, 'admission': 1}, 'Exact original lease boundaries required'
exec(compile(ast.fix_missing_locations(_tree), __file__, 'exec'), globals())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('manifest', type=Path)
    launch(parser.parse_args().manifest)
