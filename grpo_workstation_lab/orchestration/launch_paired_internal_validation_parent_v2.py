"""Original matched internal paired eval with reviewed optional model_path fallback."""
import ast
import inspect
from types import FunctionType
import launch_paired_internal_validation_parent_v1 as _paired_parent_source_v2

for name, value in _paired_parent_source_v2.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _paired_parent_source_v2.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _paired_parent_source_v2.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import paired_internal_validation_common_v2 as v

ENTRY = LAB / 'adapters/paired_internal_validation_entry_v2.py'
RUNNER = LAB / 'adapters/paired_internal_validation_capture_v2.py'
PACKET = LAB / 'reports/paired_internal_validation_model_path_v1_CPU_candidate.json'
_generic_build = FunctionType(_paired_parent_source_v2._generic_build.__code__,
    {**_paired_parent_source_v2._generic_build.__globals__, 'ENTRY': ENTRY, 'RUNNER': RUNNER})
_original_build_v2 = build


def build(args, bundle):
    manifest = _original_build_v2(args, bundle)
    manifest['independent_validator_review'] = args.validator_review
    return manifest


_original_source_pins_v2 = source_pins


def source_pins():
    pins = _original_source_pins_v2()
    for packet in (LAB / 'reports/paired_internal_validation_v1_CPU_launch_candidate.json',
            LAB / 'reports/PP1_three_actor_K6_model_path_v1_CPU_hotfix.json'):
        for relative, digest in c.load(packet)['source_sha256'].items():
            c.require(relative not in pins or pins[relative] == digest, 'Reused paired/model_path source differs')
            c.require(c.sha(ROOT / relative) == digest, 'Reused paired/model_path source changed')
            pins[relative] = digest
        pins[str(packet.relative_to(ROOT))] = c.sha(packet)
    for path in (LAB / 'tests/test_paired_internal_validation_model_path_v1.py',
            LAB / 'reports/paired_internal_validation_model_path_v1_CPU_checks.log'):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


_original_bind_live_v2 = bind_live


def bind_live(manifest):
    review = first.review_gate(manifest['independent_validator_review'],
        'paired_internal_validation_model_path_v1_independent_source_review', PACKET)
    c.require(review['reviewed_packet'] == {'path': str(PACKET), 'sha256': c.sha(PACKET)},
        'Exact paired missing-model_path source review required')
    return {**_original_bind_live_v2(manifest), **first.pinned(manifest['independent_validator_review'])}


_main_tree_v2 = ast.parse(inspect.getsource(_paired_parent_source_v2.main))
_main_changes_v2 = {'options': 0, 'specs': 0}
for node in ast.walk(_main_tree_v2):
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('completion', 'first-cycle')":
        node.elts.append(ast.Constant('validator-review')); _main_changes_v2['options'] += 1
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('completion', 'first_cycle')":
        node.elts.append(ast.Constant('validator_review')); _main_changes_v2['specs'] += 1
assert _main_changes_v2 == {'options': 1, 'specs': 1}, 'Exact paired review CLI boundary required'
exec(compile(ast.fix_missing_locations(_main_tree_v2), __file__, 'exec'), globals())

if __name__ == '__main__': main()
