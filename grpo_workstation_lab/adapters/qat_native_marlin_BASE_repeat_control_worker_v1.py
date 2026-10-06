"""Bounded baseline0/baseline1/cache cause control; optional COMMON determinism."""
import ast
import copy
import inspect
from types import FunctionType

import qat_native_marlin_BASE_partial_worker_v1 as _repeat_template_v1

for name, value in _repeat_template_v1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _repeat_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _repeat_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__; globals()[name] = function

import qat_native_marlin_BASE_repeat_control_comparison_v1 as benchmark


_preflight_tree = ast.parse(inspect.getsource(_repeat_template_v1.preflight))
_preflight_tree.body[0].name = '_original_control_preflight'
_preflight_changes = {'kind': 0, 'namespace': 0, 'mode': 0, 'branches': 0}
for node in ast.walk(_preflight_tree):
    if isinstance(node, ast.Constant):
        mapping = {'qat_native_marlin_BASE_partial_parent_v1': ('qat_native_marlin_BASE_repeat_control_parent_v1', 'kind'),
            r'RESUMBASECACHE[A-Z0-9]{1,48}': (r'RESUMBASECACHEREPEAT[A-Z0-9]{1,32}', 'namespace'),
            'historical_initial_BASE_group1_partial_zero_step': ('historical_initial_BASE_group1_partial_repeat_control', 'mode')}
        if isinstance(node.value, str) and node.value in mapping:
            node.value, label = mapping[node.value]; _preflight_changes[label] += 1
    if isinstance(node, ast.List) and ast.unparse(node) == "['baseline', 'whole_cpu_cache']":
        node.elts = [ast.Constant(name) for name in benchmark.BRANCHES]; _preflight_changes['branches'] += 1
exec(compile(ast.fix_missing_locations(_preflight_tree), __file__, 'exec'), globals())
if _preflight_changes != {'kind': 1, 'namespace': 1, 'mode': 1, 'branches': 1}:
    raise ValueError('Pinned original control preflight structure changed')


def preflight(path):
    manifest, metadata, inputs = _original_control_preflight(path)
    require(type(manifest.get('control_deterministic_algorithms')) is bool
        and manifest.get('control_deterministic_warn_only') is False,
        'Explicit COMMON deterministic control setting required')
    prior = manifest['prior_comparison']
    expected = LAB / 'experiments/RESUMBASECACHEPARTIAL1/rank_0_result.json'
    require(Path(prior['path']).resolve() == expected and controls.digest(controls.pinned(expected,
        manifest['source_sha256'])) == prior['sha256'], 'Exact actual prior negative-gradient comparison required')
    previous = controls.read_json(expected)
    require(previous['rank'] == 0 and previous['initial_BASE_diagnostic'] is True
        and previous['partial_workload'] is True and previous['optimizer_steps'] == 0
        and previous['gradient_comparison']['all_six_ranks_exact_equal'] is False
        and previous['gradient_comparison']['comparison_tolerance'] is None
        and previous['branches']['whole_cpu_cache']['all240_packed_buffers_match_baseline'] is True
        and previous['branches']['whole_cpu_cache']['all_original_call_selected_forward_outputs_exact_equal'] is True,
        'Preserve actual byte-equal-forward but unequal-gradient finding')
    if manifest['control_deterministic_algorithms']:
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8',
            'Common deterministic CUDA control requires declared workspace before CUDA initialization')
    inputs['control_deterministic_algorithms'] = manifest['control_deterministic_algorithms']
    return manifest, metadata, inputs


_immutable_original = immutable_inputs


def immutable_inputs(manifest):
    result = _immutable_original(manifest)
    path = controls.pinned(manifest['prior_comparison']['path'], manifest['source_sha256'])
    result[str(path)] = controls.digest(path)
    return result


_changes = {'branches': 0, 'comparison': 0, 'times': 0, 'positive': 0, 'evidence': 0}


class RepeatControl(ast.NodeTransformer):
    def visit_Tuple(self, node):
        if ast.unparse(node) == "('baseline', 'whole_cpu_cache')":
            _changes['branches'] += 1
            node.elts = [ast.Constant(name) for name in benchmark.BRANCHES]
        return self.generic_visit(node)

    def visit_Assign(self, node):
        text = ast.unparse(node)
        if text.startswith('comparison = compare_gradients('):
            _changes['comparison'] += 1
            return ast.parse("comparison = {name: compare_gradients(branches[left]['diagnostic_gradients'], "
                "branches[right]['diagnostic_gradients'], device) for name, left, right in "
                "(('baseline0_vs_baseline1', 'baseline0', 'baseline1'), "
                "('baseline1_vs_cache', 'baseline1', 'whole_cpu_cache'), "
                "('baseline0_vs_cache', 'baseline0', 'whole_cpu_cache'))}").body[0]
        if text == 'baseline_seconds, prefix_seconds = times.tolist()':
            _changes['times'] += 1
            return ast.parse('baseline0_seconds, baseline1_seconds, cache_seconds = times.tolist()').body[0]
        node = self.generic_visit(node)
        if isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'evidence':
            _changes['evidence'] += 1
            node.value.keys.extend([ast.Constant('comparison_control'), ast.Constant('control_deterministic_algorithms')])
            node.value.values.extend([ast.Constant(True), ast.parse("manifest['control_deterministic_algorithms']", mode='eval').body])
        return node

    def visit_Call(self, node):
        if ast.unparse(node).startswith('require(baseline_seconds > 0 and prefix_seconds > 0,'):
            _changes['positive'] += 1
            return ast.parse("require(all(value > 0 for value in (baseline0_seconds, baseline1_seconds, cache_seconds)), "
                "'Positive actual synchronized control backward times required')", mode='eval').body
        return self.generic_visit(node)

    def visit_Dict(self, node):
        node = self.generic_visit(node)
        for index, (key, value) in enumerate(zip(node.keys, node.values)):
            if not isinstance(key, ast.Constant): continue
            if key.value == 'gradient_comparison': key.value = 'gradient_comparisons'
            elif key.value == 'branch_order':
                node.values[index] = ast.List(elts=[ast.Constant(name) for name in benchmark.BRANCHES], ctx=ast.Load())
            elif key.value == 'backward_elapsed_max_rank_seconds':
                node.values[index] = ast.parse("{'baseline0': baseline0_seconds, 'baseline1': baseline1_seconds, 'whole_cpu_cache': cache_seconds}", mode='eval').body
            elif key.value == 'backward_elapsed_fraction':
                key.value = 'cache_over_baseline1_backward_fraction'
                node.values[index] = ast.parse('cache_seconds / baseline1_seconds', mode='eval').body
            elif key.value == 'backward_half_elapsed_observed':
                key.value = 'partial_cache_half_elapsed_observed'
                node.values[index] = ast.parse('cache_seconds <= baseline1_seconds / 2', mode='eval').body
            elif key.value == 'timing_scope':
                node.values[index] = ast.Constant('One initialization, exactly baseline0/baseline1/cache, same six original calls/RNG; COMMON declared deterministic flag. No step/export, tolerance, cause conclusion or full speed admission.')
        return node


_run_tree = copy.deepcopy(_repeat_template_v1._run_tree)
_run_tree.body[0].name = '_control_run'
exec(compile(ast.fix_missing_locations(RepeatControl().visit(_run_tree)), __file__, 'exec'), globals())
if _changes != {'branches': 2, 'comparison': 1, 'times': 1, 'positive': 1, 'evidence': 1}:
    raise ValueError('Pinned bounded three-branch control structure changed: ' + str(_changes))


def run(path):
    import torch
    manifest = controls.read_json(path)
    requested = manifest['control_deterministic_algorithms']
    require(type(requested) is bool and not torch.cuda.is_initialized(), 'Set COMMON mode before any CUDA initialization')
    if requested:
        require(os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8', 'Exact declared deterministic workspace required')
    prior = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(requested, warn_only=False)
    try:
        return _control_run(path)
    finally:
        torch.use_deterministic_algorithms(prior[0], warn_only=prior[1])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
