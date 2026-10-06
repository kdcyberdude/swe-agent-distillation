"""One BASE initialization, two complete original group branches; zero step/export."""
import ast
import copy
import inspect
from types import FunctionType

import qat_native_marlin_BASE_partial_worker_v1 as _full_template_v1

for name, value in _full_template_v1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _full_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _full_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; globals()[name] = function

import qat_native_marlin_BASE_full_comparison_v1 as benchmark
import BASE_cache_resolved_control_gate_v1 as control_gate

_preflight_tree = ast.parse(inspect.getsource(_full_template_v1.preflight))
_preflight_tree.body[0].name = '_original_full_preflight'
_preflight_changes = {'kind': 0, 'namespace': 0, 'mode': 0, 'selection': 0, 'partial': 0, 'count': 0, 'timeout': 0}


class FullAdmission(ast.NodeTransformer):
    def visit_Constant(self, node):
        mapping = {'qat_native_marlin_BASE_partial_parent_v1': ('qat_native_marlin_BASE_full_parent_v1', 'kind'),
            r'RESUMBASECACHE[A-Z0-9]{1,48}': (r'RESUMBASECACHEFULL[A-Z0-9]{1,32}', 'namespace'),
            'historical_initial_BASE_group1_partial_zero_step': ('historical_initial_BASE_group1_full_zero_step', 'mode'),
            'first_real_original_call_per_rank': ('all_original_calls', 'selection')}
        if isinstance(node.value, str) and node.value in mapping:
            node.value, label = mapping[node.value]; _preflight_changes[label] += 1
        return node

    def visit_Compare(self, node):
        text = ast.unparse(node)
        for expression, value, label in (("manifest.get('partial_workload') is True", False, 'partial'),
            ("manifest.get('selected_original_calls') == 6", 144, 'count'),
            ("request['timeout_seconds'] == 1800", 10800, 'timeout')):
            if text == expression:
                _preflight_changes[label] += 1; node.comparators[0] = ast.Constant(value)
        return self.generic_visit(node)


exec(compile(ast.fix_missing_locations(FullAdmission().visit(_preflight_tree)), __file__, 'exec'), globals())
if _preflight_changes != {name: 1 for name in _preflight_changes}:
    raise ValueError('Pinned full group admission changed: ' + str(_preflight_changes))


def preflight(path):
    manifest = controls.read_json(path)
    gate = control_gate.verify(manifest['resolved_control_verdict'])
    require(manifest['branch_backend'] == gate['branch_backend']
        and manifest['control_deterministic_algorithms'] == gate['branch_backend']['control_deterministic_algorithms']
        and manifest['control_deterministic_warn_only'] is False,
        'Full diagnostic must preserve actual resolved COMMON control backend')
    for relative, digest in gate['source_and_evidence_sha256'].items():
        require(manifest['source_sha256'].get(relative) == digest, 'Resolved actual control evidence must be source pinned')
    manifest, metadata, inputs = _original_full_preflight(path)
    inputs['control_deterministic_algorithms'] = manifest['control_deterministic_algorithms']
    return manifest, metadata, inputs


_immutable_original = immutable_inputs


def immutable_inputs(manifest):
    result = _immutable_original(manifest)
    for relative, digest in control_gate.verify(manifest['resolved_control_verdict'])['source_and_evidence_sha256'].items():
        result[str(ROOT / relative)] = digest
    return result


_changes = {'loop': 0, 'evidence': 0, 'comparison': 0, 'final': 0}


class FullTiming(ast.NodeTransformer):
    def visit_For(self, node):
        node = self.generic_visit(node)
        if ast.unparse(node.target) == 'branch':
            _changes['loop'] += 1
            node.body.insert(0, ast.parse('whole_branch_started = time.monotonic()').body[0])
            node.body.extend(ast.parse("""
torch.cuda.synchronize(device)
dist.barrier()
branches[branch]['whole_branch_wall_seconds_including_gradient_IO'] = time.monotonic() - whole_branch_started
""").body)
        return node

    def visit_Assign(self, node):
        node = self.generic_visit(node)
        if len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name): return node
        if node.targets[0].id == 'evidence':
            _changes['evidence'] += 1
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and key.value == 'partial_workload': value.value = False
                elif isinstance(key, ast.Constant) and key.value == 'selected_original_calls': value.value = 144
            node.value.keys.extend([ast.Constant('control_deterministic_algorithms'), ast.Constant('resolved_control_verdict')])
            node.value.values.extend([ast.parse("manifest['control_deterministic_algorithms']", mode='eval').body,
                ast.parse("manifest['resolved_control_verdict']", mode='eval').body])
        elif node.targets[0].id == 'comparison':
            _changes['comparison'] += 1
            return [*ast.parse("""
wall = torch.tensor([branches[branch]['whole_branch_wall_seconds_including_gradient_IO']
    for branch in ('baseline', 'whole_cpu_cache')], dtype=torch.float64, device=device)
charged = wall + (loaded - started)
shared = torch.tensor(loaded - started, dtype=torch.float64, device=device)
dist.all_reduce(wall, op=dist.ReduceOp.MAX)
dist.all_reduce(charged, op=dist.ReduceOp.MAX)
dist.all_reduce(shared, op=dist.ReduceOp.MAX)
whole_baseline_seconds, whole_cache_seconds = wall.tolist()
charged_baseline_seconds, charged_cache_seconds = charged.tolist()
""").body, node]
        return node

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        keys = {key.value for key in node.keys if isinstance(key, ast.Constant)}
        if 'gradient_comparison' in keys and 'branch_order' in keys:
            _changes['final'] += 1
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == 'timing_scope':
                    value.value = ('Both arms run every original144 call/24round, original full native audit/objective, '
                        'all240 prepared hashes and actual all-action selected-output hashes. Whole branch wall includes '
                        'gradient reset/RNG restoration/branch directory, synchronization, named gradient I/O and branch JSON. '
                        'One actual shared factory25/preflight startup is reported separately and charged once to each '
                        'matched zero-step arm. Pair gradient comparison/final receipt I/O is common diagnostic overhead. '
                        'No optimizer/update/export/rollout/resume/end-to-end speed claim.')
            for key, expression in {
                'complete_group_backward': 'True',
                'shared_preflight_and_initialization_max_rank_seconds': 'shared.item()',
                'whole_branch_elapsed_max_rank_seconds_including_gradient_IO': "{'baseline': whole_baseline_seconds, 'whole_cpu_cache': whole_cache_seconds}",
                'matched_zero_step_workload_elapsed_max_rank_seconds_charging_shared_initialization_once_per_arm': "{'baseline': charged_baseline_seconds, 'whole_cpu_cache': charged_cache_seconds}",
                'matched_zero_step_elapsed_fraction': 'charged_cache_seconds / charged_baseline_seconds',
                'complete_zero_step_workload_half_elapsed_observed': 'charged_cache_seconds <= charged_baseline_seconds / 2',
            }.items():
                node.keys.append(ast.Constant(key)); node.values.append(ast.parse(expression, mode='eval').body)
        return node


_run_tree = copy.deepcopy(_full_template_v1._run_tree)
_run_tree.body[0].name = '_full_run'
exec(compile(ast.fix_missing_locations(FullTiming().visit(_run_tree)), __file__, 'exec'), globals())
if _changes != {'loop': 1, 'evidence': 1, 'comparison': 1, 'final': 1}:
    raise ValueError('Pinned full diagnostic timing structure changed: ' + str(_changes))


def run(path):
    import torch
    manifest = controls.read_json(path)
    requested = manifest['control_deterministic_algorithms']
    require(type(requested) is bool and not torch.cuda.is_initialized(), 'COMMON backend setting precedes CUDA')
    if requested:
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Common strict control workspace required')
    prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(requested, warn_only=False)
    try: return _full_run(path)
    finally: torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
