"""Bounded partial diagnostic; no complete-group/cycle/speed qualification."""
import ast
import inspect
from types import FunctionType

import qat_native_marlin_short_CPU_cache_worker_v1 as _partial_cache_worker_template_v1

for name, value in _partial_cache_worker_template_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _partial_cache_worker_template_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _partial_cache_worker_template_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import qat_native_marlin_short_CPU_cache_partial_comparison_v1 as benchmark
_full_preflight = preflight


def preflight(path):
    manifest, metadata, inputs = _full_preflight(path)
    require(manifest.get('partial_workload') is True and manifest.get('selected_original_calls') == 6
        and manifest.get('selection') == 'first_real_original_call_per_rank',
        'Explicit partial six-call component scope required')
    return manifest, metadata, inputs


_evidence_changes = 0


class PartialReceipts(ast.NodeTransformer):
    def visit_Constant(self, node):
        if node.value == 'prefix': node.value = 'whole_cpu_cache'
        return node

    def visit_Assign(self, node):
        global _evidence_changes
        node = self.generic_visit(node)
        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id == 'evidence':
            _evidence_changes += 1
            for name, value in {'partial_workload': True, 'selected_original_calls': 6,
                'complete_group_backward': False, 'complete_cycle_verified': False, 'full_K6_speed_qualification': False}.items():
                node.value.keys.append(ast.Constant(name)); node.value.values.append(ast.Constant(value))
        return node


_run_tree = ast.parse(inspect.getsource(_partial_cache_worker_template_v1._short_cache_worker_template_v1.run))
exec(compile(ast.fix_missing_locations(PartialReceipts().visit(_run_tree)), __file__, 'exec'), globals())
if _evidence_changes != 1:
    raise ValueError('Pinned partial worker receipt structure changed')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    run(parser.parse_args().manifest)
