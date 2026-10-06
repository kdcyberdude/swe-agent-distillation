"""Original lease transaction with the explicit214GiB/6GiB-Docker successor."""
import ast
import copy
from types import FunctionType
import lease_run_PP1_three_actor_v1 as _resource_lease_source_v2

for name, value in _resource_lease_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _resource_lease_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _resource_lease_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound


def three_slot_admission(manifest):
    import PP1_three_actor_K6_resource214_gate_v1 as gate
    req = manifest['resource_request']
    gate.proof.require(manifest['kind'] == 'fresh_grounded_PP1_three_actor_K6_parent_v2'
        and manifest['parallel_attempts'] == 3 and req['docker_slots'] == 3
        and req['host_ram_peak_gib_estimate'] == gate.COLLECTOR_GiB and req['cpu_threads'] == 8
        and req['physical_gpu_indices'] == [] and req['host_ram_reserve_gib'] == 0
        and manifest['Docker_memory_limit_bytes'] == gate.DOCKER_GiB * 2**30,
        'Three slots require the explicit reviewed214GiB/actual6GiB-Docker collector')
    gate.launch_review(manifest['independent_launch_review'])
    gate.resource_review(manifest['independent_resource_review'])
    gate.actual_capacity_bundle(manifest['actor_binding_bundle'])
    pins = gate.proof.load(gate.PACKET)['source_sha256']
    gate.proof.require(all(manifest['source_sha256'].get(path) == digest for path, digest in pins.items()),
        'Exact reviewed resource214 source required')


_resource_lease_tree_v2 = copy.deepcopy(_resource_lease_source_v2._tree)
_resource_lease_changes_v2 = 0
for node in ast.walk(_resource_lease_tree_v2):
    if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 220:
        node.value = 214; _resource_lease_changes_v2 += 1
assert _resource_lease_changes_v2 == 1, 'Exact original pool ceiling required'
exec(compile(ast.fix_missing_locations(_resource_lease_tree_v2), __file__, 'exec'), globals())

if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('manifest', type=Path)
    launch(parser.parse_args().manifest)
