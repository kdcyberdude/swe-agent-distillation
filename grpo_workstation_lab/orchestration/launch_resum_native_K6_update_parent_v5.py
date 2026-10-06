"""V6 update admission with an explicit new conditional packed-storage source."""
import ast
import copy
from types import FunctionType

import launch_resum_native_K6_update_parent_v4 as _profile_update_source
for name, value in _profile_update_source.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _profile_update_source.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _profile_update_source.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__; globals()[name] = bound
import native_V6_short_CPU_cache_source_compatibility_v1 as profile

PACKET = PARENT_PACKET = profile.PACKET
LEARNER = G / 'adapters/resum_grpo_training_native_value_v6_short_CPU_cache_v1.py'
PROFILE_REVIEW = None


def execution_review():
    profile.profile_review(PROFILE_REVIEW)
    return {'kind': 'resum_grpo_training_native_value_v6_source_review', 'status': 'pass',
        'source_sha256': profile.source_pins(), 'independent_profile_source_review': PROFILE_REVIEW,
        'review_scope': 'New storage/source/reader deltas; unchanged V6 mathematics reviewed separately',
        'GPU_runtime_review_claim': False}


_ready_profile_tree = copy.deepcopy(_profile_update_source._ready_tree_v4)
_ready_profile_tree.body[0].name = '_profile_cpu_ready'
_ready_profile_changes = 0
for node in ast.walk(_ready_profile_tree):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'resum_grpo_training_native_value_v6':
                alias.name = 'resum_grpo_training_native_value_v6_short_CPU_cache_v1'; _ready_profile_changes += 1
c.require(_ready_profile_changes == 1, 'Exact original all-action/full6 CPU gate import required')
exec(compile(ast.fix_missing_locations(_ready_profile_tree), __file__, 'exec'), globals())


def cpu_ready(spec):
    return _profile_cpu_ready({**spec, 'resume_compatibility': spec.get('resume_compatibility'),
        'cache_qualification': spec.get('cache_qualification')})


_build_profile_tree = copy.deepcopy(_profile_update_source._build_tree_v4)
_build_profile_tree.body[0].name = '_profile_build'
_build_profile_changes = 0
for index, node in enumerate(_build_profile_tree.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('spec = {'):
        _build_profile_tree.body[0].body.insert(index + 1, ast.parse("spec['cache_qualification'] = args.cache_qualification").body[0])
        _build_profile_changes += 1; break
c.require(_build_profile_changes == 1, 'Exact original spec constructor required')
exec(compile(ast.fix_missing_locations(_build_profile_tree), __file__, 'exec'), globals())


def build(args):
    global PROFILE_REVIEW, REVIEW, REVIEW_SHA, PACKET_SHA
    if not all((args.rollouts, args.provenance)):
        c.require(not args.execute, 'Actual complete fresh group required')
        return None, {'status': 'CPU_storage_profile_staging_actual_qualification_and_new_review_required',
            'GPU_launch_performed': False, 'HTTP_requests': 0, 'optimizer_steps': 0}
    gate.current_model(); gate.launch_review(args.launch_review); gate.learner_review(args.learner_review)
    cycle = gate.first_cycle_gate(args.first_cycle)
    profile.profile_review(args.profile_review); PROFILE_REVIEW = args.profile_review
    REVIEW, REVIEW_SHA, PACKET_SHA = Path(args.profile_review['path']), args.profile_review['sha256'], p.sha(PACKET)
    manifest, ready = _profile_build(args)
    if manifest is None: return manifest, ready
    selected = ready['runtime_contract']['native_storage_selection']
    if selected['whole_CPU_cache_enabled']:
        profile.qualification_gate(selected['actual_cache_qualification'])
        command = manifest['command']; position = command.index('/usr/bin/python3')
        command.insert(position, 'CUBLAS_WORKSPACE_CONFIG=:4096:8')
        command.extend(['--cache-qualification', args.cache_qualification['path'],
            '--cache-qualification-sha', args.cache_qualification['sha256']])
    manifest.update(kind='resum_native_K6_update_parent_v5', independent_launch_review=args.launch_review,
        independent_learner_review=args.learner_review, independent_profile_source_review=args.profile_review,
        first_actual_cycle=args.first_cycle, current_checkpoint_full_hash_and_identity=gate.current_model(),
        resume_compatibility=None if args.resume_compatibility is None else link(args.resume_compatibility),
        native_storage_selection=selected)
    manifest['source_sha256'].update(cycle['source_and_raw_proofs'])
    for spec in (args.launch_review, args.learner_review, args.profile_review, args.first_cycle, gate.current_model()):
        manifest['source_sha256'].update(gate.pinned(spec))
    if args.resume_compatibility: manifest['source_sha256'].update(gate.pinned(link(args.resume_compatibility)))
    if selected['whole_CPU_cache_enabled']: manifest['source_sha256'].update(gate.pinned(args.cache_qualification))
    return manifest, ready


def execute(manifest, ready):
    global PROFILE_REVIEW
    gate.current_model(); gate.launch_review(manifest['independent_launch_review'])
    gate.learner_review(manifest['independent_learner_review']); gate.first_cycle_gate(manifest['first_actual_cycle'])
    PROFILE_REVIEW = manifest['independent_profile_source_review']; profile.profile_review(PROFILE_REVIEW)
    if manifest['native_storage_selection']['whole_CPU_cache_enabled']:
        profile.qualification_gate(manifest['native_storage_selection']['actual_cache_qualification'])
    return _execute_v4(manifest, ready)


_cli_profile_tree = copy.deepcopy(_profile_update_source._cli_v4)
_cli_profile_changes = 0
for node in ast.walk(_cli_profile_tree):
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first-cycle', 'launch-review', 'learner-review')":
        node.elts += [ast.Constant('profile-review'), ast.Constant('cache-qualification')]; _cli_profile_changes += 1
    if isinstance(node, ast.Tuple) and ast.unparse(node) == "('first_cycle', 'launch_review', 'learner_review')":
        node.elts += [ast.Constant('profile_review'), ast.Constant('cache_qualification')]; _cli_profile_changes += 1
c.require(_cli_profile_changes == 2, 'Exact original explicit review CLI boundaries required')
exec(compile(ast.fix_missing_locations(_cli_profile_tree), __file__, 'exec'), globals())

if __name__ == '__main__': main()
