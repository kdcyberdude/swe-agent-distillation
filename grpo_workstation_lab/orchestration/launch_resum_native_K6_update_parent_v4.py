"""Original six-rank update; explicit three-owner proof and full6 resume gates."""
import ast
import copy
from types import FunctionType

import launch_resum_native_K6_update_parent_v3 as source
for name, value in source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import PP1_three_actor_K6_gate_v1 as gate

PACKET = PARENT_PACKET = gate.PACKET
REGISTRY = G / 'orchestration/resum_grpo_training_native_value_admissions_v6.json'
LEARNER = G / 'adapters/resum_grpo_training_native_value_v6.py'
REVIEW = REVIEW_SHA = PACKET_SHA = None


def execution_review():
    spec = {'path': str(REVIEW), 'sha256': REVIEW_SHA}
    gate.launch_review(spec)
    return {'kind': 'resum_grpo_training_native_value_v6_source_review', 'status': 'pass',
        'source_sha256': c.load(PACKET)['source_sha256'], 'reused_three_actor_source_review': spec,
        'reused_unchanged_core_review': {'path': str(gate.LEARNER_REVIEW), 'sha256': gate.LEARNER_REVIEW_SHA},
        'review_scope': 'Explicit reviewed per-attempt consumer and unchanged V5 core execution binding', 'GPU_runtime_review_claim': False}


_ready_tree_v4 = copy.deepcopy(source._ready_tree_v3)
_ready_tree_v4.body[0].name = '_cpu_ready_v4'
_counts = {'learner': 0, 'geometry': 0}
for node in ast.walk(_ready_tree_v4):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'resum_grpo_training_native_value_v5': alias.name = 'resum_grpo_training_native_value_v6'; _counts['learner'] += 1
    if isinstance(node, ast.Call) and ast.unparse(node).startswith("c.require(native['binding']['schema_version'] == 2"):
        node.func = ast.parse('learner.multi.validate_group_bundle', mode='eval').body
        node.args = [ast.parse("learner._GROUP['binding']", mode='eval').body,
            ast.parse("native['actor_binding_bundle']", mode='eval').body]; node.keywords = []; _counts['geometry'] += 1
# Preserve the original checked complete-group link from preparation.
for node in ast.walk(_ready_tree_v4):
    if isinstance(node, ast.Call) and ast.unparse(node.func) == 'learner.multi.validate_group_bundle':
        node.args[0] = ast.parse("learner.checked_link(preparation['complete_group_binding'])", mode='eval').body
c.require(_counts == {'learner': 1, 'geometry': 1}, 'Exact original strict CPU/resume boundaries required')
exec(compile(ast.fix_missing_locations(_ready_tree_v4), __file__, 'exec'), globals())


def cpu_ready(spec):
    return _cpu_ready_v4({**spec, 'resume_compatibility': spec.get('resume_compatibility')})


_build_tree_v4 = copy.deepcopy(source._build_tree_v3); _build_tree_v4.body[0].name = '_build_v4'
_count = 0
for node in ast.walk(_build_tree_v4):
    if isinstance(node, ast.Constant) and node.value == 'resum_grpo_training_native_value_v5_source_review':
        node.value = 'resum_grpo_training_native_value_v6_source_review'; _count += 1
c.require(_count == 1, 'Exact source review namespace required')
exec(compile(ast.fix_missing_locations(_build_tree_v4), __file__, 'exec'), globals())


def build(args):
    global REVIEW, REVIEW_SHA, PACKET_SHA
    if not all((args.rollouts, args.provenance)):
        c.require(not args.execute, 'Actual complete three-owner group required')
        return None, {'status': 'CPU_dry_actual_three_PP1_group_full6_resume_reviews_first_cycle_required',
            'launch_admitted': False, 'GPU_launch_performed': False, 'GPU_actions': 0, 'HTTP_requests': 0,
            'factory': 'qat_bf16_recomputed_policy_v25', 'physical_gpu_indices': list(range(6))}
    gate.current_model(); gate.launch_review(args.launch_review); gate.learner_review(args.learner_review)
    cycle = gate.first_cycle_gate(args.first_cycle)
    REVIEW, REVIEW_SHA, PACKET_SHA = Path(args.launch_review['path']), args.launch_review['sha256'], p.sha(PACKET)
    manifest, ready = _build_v4(args)
    if manifest is None: return manifest, ready
    manifest.update(kind='resum_native_K6_update_parent_v4', independent_launch_review=args.launch_review,
        independent_learner_review=args.learner_review, first_actual_cycle=args.first_cycle,
        current_checkpoint_full_hash_and_identity=gate.current_model(),
        resume_compatibility=None if args.resume_compatibility is None else link(args.resume_compatibility))
    manifest['source_sha256'].update(cycle['source_and_raw_proofs'])
    for spec in (args.launch_review, args.learner_review, args.first_cycle, gate.current_model()): manifest['source_sha256'].update(gate.pinned(spec))
    if args.resume_compatibility: manifest['source_sha256'].update(gate.pinned(link(args.resume_compatibility)))
    return manifest, ready


_execution_v4 = copy.deepcopy(source._execution_v3); _execution_v4.body[0].name = '_execute_v4'
for node in ast.walk(_execution_v4):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        node.value = {'resum_grpo_training_native_value_admissions_v5': 'resum_grpo_training_native_value_admissions_v6',
            'parent_bound_source_execution_review_v5.json': 'parent_bound_source_execution_review_v6.json'}.get(node.value, node.value)
exec(compile(ast.fix_missing_locations(_execution_v4), __file__, 'exec'), globals())


def execute(manifest, ready):
    global REVIEW, REVIEW_SHA
    gate.current_model(); gate.launch_review(manifest['independent_launch_review'])
    gate.learner_review(manifest['independent_learner_review']); gate.first_cycle_gate(manifest['first_actual_cycle'])
    REVIEW, REVIEW_SHA = Path(manifest['independent_launch_review']['path']), manifest['independent_launch_review']['sha256']
    return _execute_v4(manifest, ready)


_cli_v4 = copy.deepcopy(source._cli_v3)
for node in ast.walk(_cli_v4):
    if isinstance(node, ast.Constant) and node.value == 'RESUMNATIVEK6UPDATE1': node.value = 'RESUMNATIVEK6UPDATE2'
    if isinstance(node, ast.Call) and ast.unparse(node).startswith("parser.add_argument('--policy-version'"):
        for kw in node.keywords:
            if kw.arg == 'default': kw.value = ast.Constant('native-p1')
    if isinstance(node, ast.Call) and ast.unparse(node).startswith("parser.add_argument('--next-policy-version'"):
        for kw in node.keywords:
            if kw.arg == 'default': kw.value = ast.Constant('native-p2')
exec(compile(ast.fix_missing_locations(_cli_v4), __file__, 'exec'), globals())

if __name__ == '__main__': main()
