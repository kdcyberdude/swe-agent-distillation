"""Default-off original current-route warm/reset/Adam1 scheduling diagnostic."""
import sys
if __name__ == '__main__' and '--run' not in sys.argv:
    print('{"default_off":true,"GPU_calls":0}'); raise SystemExit
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
OLD = 'sft31-current-first-local-attention-reference-resume-20261011-'
PREFIX = 'sft31-astra-reverse-prefetch-resume-20261011-'
_path = HERE / (OLD + 'worker-v1.py')
_scope = {'__name__': 'reverse_frozen_current_endpoint', '__file__': str(_path)}
exec(compile(_path.read_bytes(), str(_path), 'exec'), _scope)
_source = _scope['_compiled'].replace(OLD, PREFIX)
_edits = (
    ("changed = {'schema', 'job_label', 'source_sha256', 'numerical_capture'}",
     "changed = {'schema', 'job_label', 'source_sha256', 'numerical_capture', 'budget'}"),
    ("    capture = plan['numerical_capture']",
     "    require(plan['budget'] == bounded_budget(earned['budget']), 'Exact smaller scheduling-screen budget')\n    capture = plan['numerical_capture']"),
    ("    factory = FunctionType(base.build_route.__code__, namespace, 'build_route')",
     "    require(arm == 'candidate', 'Current placement/cache route only')\n    namespace['_ready'] = reverse_ready(ready, plan)\n    namespace['PlacementRuntime'] = reverse_runtime(runtime_class)\n    factory = FunctionType(base.build_route.__code__, namespace, 'build_route')"),
    ("    route = factory(earned, output)",
     "    route = factory(earned, output)\n    require(any(cls.__name__ == 'ReverseLayerProtocol' for cls in route.cache_protocol.__mro__), 'Actual cache protocol inherits reverse builder before install')"),
)
for _before, _after in _edits:
    if _source.count(_before) != 1:
        raise ValueError('Exact current endpoint seam: ' + _before)
    _source = _source.replace(_before, _after, 1)
exec(compile(_source, __file__ + ':original_current_Adam1_reverse_binding', 'exec'), globals())
COST = {**COST, 'arm_seconds_max': 180, 'observer_clone_bytes_per_arm': 0,
        'artifact_bytes_per_arm': 32 * 2**20, 'source_metadata_bytes': 64 * 2**20}


def bounded_budget(original):
    return {**original, 'queue_seconds': 180, 'controller_seconds': 170,
            'child_seconds': 150, 'rank_seconds': 150, 'worker_seconds': 150}


def require_reverse(plan):
    contract = plan['numerical_capture']['contract']
    require(contract['productive_updates'] == 1 and contract['backward_prefetch'] is True
            and contract['phases'] == ['forward', 'backward']
            and contract['expected_counts'] == dict(raw_gathers=237, async_gathers=236,
                synchronous_gathers=1, outer_entries=240, private_VJPs=1400,
                first_backward_drains=2, layer_device_joins=478)
            and contract['raw_cap_bytes_per_rank'] == 3346366464
            and contract['tensor_clone_bytes'] == 0,
            'Explicit exact original Adam1 reverse opt-in/count/cap contract')


def reverse_ready(ready, plan):
    require_reverse(plan)
    patch = load(HERE / (PREFIX + 'candidate-v2.py'), 'current_reverse_builder_patch')
    current = ast.get_source_segment(ready._ready_source,
        next(n for n in ast.parse(ready._ready_source).body
             if isinstance(n, ast.FunctionDef) and n.name == 'build_binding'))
    rendered = patch.render_build_binding(current, enabled=True)
    namespace = {**ready.build_route.__globals__, '_screen_budget': bounded_budget}
    exec(compile(rendered, str(ENTRY) + ':exact_reverse_continuous_builder', 'exec'), namespace)
    original_factory = ast.get_source_segment(ready._ready_source,
        next(n for n in ast.parse(ready._ready_source).body
             if isinstance(n, ast.FunctionDef) and n.name == 'build_route'))
    header = 'def build_route(plan, output):'
    bounded_header = header + "\n    plan = {**plan, 'budget': _screen_budget(plan['budget'])}"
    require(original_factory.count(header) == 1, 'Exact private Ready budget entry')
    bounded_factory = original_factory.replace(header, bounded_header, 1)
    require(bounded_factory.replace(bounded_header, header, 1) == original_factory,
            'Ready factory budget-only inverse after original earned-plan validation')
    exec(compile(bounded_factory, str(ENTRY) + ':private_Ready_smaller_budget', 'exec'), namespace)
    private = SimpleNamespace(**vars(ready))
    private.build_route = namespace['build_route']
    private.reverse_builder_source = rendered
    return private


def reverse_counts(native):
    require(native['passes'] == 2 and native['raw_gathers'] == 237
            and native['outer_entries'] == 240 and native['private_VJPs'] == 1400,
            'Original warm plus Adam1 count geometry')
    return {**native, 'async_gathers': 236, 'synchronous_gathers': 1}


def reverse_runtime(parent):
    class ReverseRuntime(parent):
        def report(self):
            result = super().report()
            result['combined_counts'] = reverse_counts(result['combined_counts'])
            return result
    return ReverseRuntime


if __name__ == '__main__':
    main()
