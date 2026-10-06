"""V5 update admission with explicit reviews, V4 compatibility and current boot."""
import ast
import copy
import inspect
from types import FunctionType

import launch_resum_native_K6_update_parent_v2 as _update_source_v3
for name, value in _update_source_v3.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _update_source_v3.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _update_source_v3.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import single5090_native_K6_launch_chain_gate_v1 as gate

PACKET, PACKET_SHA = gate.LEARNER_PACKET, gate.LEARNER_PACKET_SHA
PARENT_PACKET = gate.PACKET
REGISTRY = G / 'orchestration/resum_grpo_training_native_value_admissions_v5.json'
LEARNER = G / 'adapters/resum_grpo_training_native_value_v5.py'
REVIEW = REVIEW_SHA = None


def execution_review():
    spec = {'path': str(REVIEW), 'sha256': REVIEW_SHA}
    gate.learner_review(spec)
    return {'kind': 'resum_grpo_training_native_value_v5_source_review', 'status': 'pass',
        'source_sha256': c.load(PACKET)['source_sha256'], 'reused_peer_review': spec,
        'review_scope': 'Explicit ROOT execution binding of the saved independent CPU source review',
        'GPU_runtime_review_claim': False}

_ready_tree_v3 = ast.parse(inspect.getsource(_update_source_v3._native_parent_source_v2.cpu_ready))
_ready_tree_v3.body[0].name = '_cpu_ready_v3'
_ready_changes_v3 = {'import': 0, 'path': 0, 'resume': 0}
for node in ast.walk(_ready_tree_v3):
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == 'resum_grpo_training_native_value_v4':
                alias.name = 'resum_grpo_training_native_value_v5'; _ready_changes_v3['import'] += 1
    if isinstance(node, ast.For) and ast.unparse(node.iter) == "('rollouts', 'provenance', 'output', 'native_current_values', 'resume')":
        node.iter.elts.append(ast.Constant('resume_compatibility')); _ready_changes_v3['path'] += 1
for index, node in enumerate(_ready_tree_v3.body[0].body):
    if isinstance(node, ast.Expr) and ast.unparse(node).startswith('learner.verify_native_values('):
        _ready_tree_v3.body[0].body[index + 1:index + 1] = ast.parse("learner._RESUME_COMPATIBILITY = args.resume_compatibility\nif args.resume is None:\n    raise ValueError('Later PP1 updates require the actual previous published checkpoint')\nnative = json.loads(args.native_current_values.read_text())\nc.require(native['binding']['schema_version'] == 2 and native['binding']['native_policy_geometry'] == learner.capture.pp1.GEOMETRY, 'This PP1 update parent requires actual schema2 all60 proof')\nlearner.verify_resume(args.resume, args.policy_version, native['policy_checkpoint'], BASE_SHA, p.sha(args.rollouts))").body
        _ready_changes_v3['resume'] += 1
        break
c.require(_ready_changes_v3 == {'import': 1, 'path': 1, 'resume': 1}, 'Exact original CPU native/resume boundary required')
exec(compile(ast.fix_missing_locations(_ready_tree_v3), __file__, 'exec'), globals())


def cpu_ready(spec):
    spec = {**spec, 'resume_compatibility': spec.get('resume_compatibility')}
    return _cpu_ready_v3(spec)


_build_tree_v3 = ast.parse(inspect.getsource(_update_source_v3._native_parent_source_v2.build))
_build_tree_v3.body[0].name = '_build_v3'
_build_changes_v3 = {'review': 0, 'review_binding': 0, 'compatibility': 0, 'argv': 0}
for node in ast.walk(_build_tree_v3):
    if isinstance(node, ast.Constant) and node.value == 'resum_grpo_training_native_value_v4_source_review':
        node.value = 'resum_grpo_training_native_value_v5_source_review'; _build_changes_v3['review'] += 1
for node in _build_tree_v3.body[0].body:
    if isinstance(node, ast.Assign) and ast.unparse(node) == 'review = c.checked(REVIEW, REVIEW_SHA)':
        node.value = ast.parse('execution_review()', mode='eval').body
        _build_changes_v3['review_binding'] += 1
for index, node in enumerate(_build_tree_v3.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith("spec = {"):
        _build_tree_v3.body[0].body[index + 1:index + 1] = ast.parse("spec['resume_compatibility'] = str(args.resume_compatibility.resolve()) if args.resume_compatibility else None").body
        _build_changes_v3['compatibility'] += 1
        break
for index, node in enumerate(_build_tree_v3.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('worker = ['):
        _build_tree_v3.body[0].body[index:index] = ast.parse("if args.resume_compatibility:\n    command.extend(['--resume-compatibility', spec['resume_compatibility']])").body
        _build_changes_v3['argv'] += 1
        break
c.require(_build_changes_v3 == {'review': 1, 'review_binding': 1, 'compatibility': 1, 'argv': 1}, 'Exact original update launch boundary required')
exec(compile(ast.fix_missing_locations(_build_tree_v3), __file__, 'exec'), globals())


def build(args):
    global REVIEW, REVIEW_SHA
    if not all((args.rollouts, args.provenance)):
        c.require(not args.execute, 'Actual complete PP1 group required')
        return None, {'status': 'CPU_dry_actual_PP1_group_reviews_first_cycle_required', 'launch_admitted': False,
            'GPU_launch_performed': False, 'GPU_actions': 0, 'HTTP_requests': 0,
            'factory': 'qat_bf16_recomputed_policy_v25', 'physical_gpu_indices': list(range(6))}
    gate.current_model()
    gate.launch_review(args.launch_review)
    gate.learner_review(args.learner_review)
    cycle = gate.first_cycle_gate(args.first_cycle)
    REVIEW, REVIEW_SHA = Path(args.learner_review['path']), args.learner_review['sha256']
    manifest, ready = _build_v3(args)
    if manifest is None: return manifest, ready
    manifest.update(kind='resum_native_K6_update_parent_v3', independent_launch_review=args.launch_review,
        independent_learner_review=args.learner_review, first_actual_cycle=args.first_cycle,
        current_checkpoint_full_hash_and_identity=gate.current_model(), resume_compatibility=(
            None if args.resume_compatibility is None else link(args.resume_compatibility)))
    manifest['source_sha256'].update(cycle['source_and_raw_proofs'])
    for spec in (args.launch_review, args.learner_review, args.first_cycle, gate.current_model()):
        manifest['source_sha256'].update(gate.pinned(spec))
    if args.resume_compatibility: manifest['source_sha256'].update(gate.pinned(link(args.resume_compatibility)))
    packet = c.load(PARENT_PACKET)
    c.verify_pins(packet['source_sha256'])
    manifest['source_sha256'].update(packet['source_sha256'])
    manifest['source_sha256'][str(PARENT_PACKET.relative_to(R))] = p.sha(PARENT_PACKET)
    return manifest, ready


_execution_v3 = copy.deepcopy(_update_source_v3._execution)
_execution_v3.body[0].name = '_execute_v3'
for node in ast.walk(_execution_v3):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        node.value = {'resum_grpo_training_native_value_admissions_v4': 'resum_grpo_training_native_value_admissions_v5',
            'parent_bound_source_execution_review_v4.json': 'parent_bound_source_execution_review_v5.json'}.get(node.value, node.value)
    if isinstance(node, ast.Call) and ast.unparse(node) == 'c.load(REVIEW)':
        node.func = ast.Name(id='execution_review', ctx=ast.Load()); node.args = []
exec(compile(ast.fix_missing_locations(_execution_v3), __file__, 'exec'), globals())


def execute(manifest, ready):
    gate.current_model()
    gate.launch_review(manifest['independent_launch_review'])
    gate.learner_review(manifest['independent_learner_review'])
    gate.first_cycle_gate(manifest['first_actual_cycle'])
    return _execute_v3(manifest, ready)


_cli_v3 = ast.parse(inspect.getsource(_update_source_v3._native_parent_source_v2.main))
_cli_added_v3 = 0
for index, node in enumerate(_cli_v3.body[0].body):
    if isinstance(node, ast.Assign) and ast.unparse(node).startswith('args = parser.parse_args('):
        _cli_v3.body[0].body[index:index] = ast.parse("parser.add_argument('--resume-compatibility', type=Path)\nfor name in ('first-cycle', 'launch-review', 'learner-review'):\n    parser.add_argument('--' + name, type=Path)\n    parser.add_argument('--' + name + '-sha')").body
        break
for index, node in enumerate(_cli_v3.body[0].body):
    if isinstance(node, ast.If) and ast.unparse(node.test) == 'args.execute':
        _cli_v3.body[0].body[index:index] = ast.parse("for name in ('first_cycle', 'launch_review', 'learner_review'):\n    path, digest = getattr(args, name), getattr(args, name + '_sha')\n    c.require((path is None) == (digest is None), 'Explicit proof path and SHA must be paired')\n    setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})").body
        _cli_added_v3 += 1
        break
c.require(_cli_added_v3 == 1, 'Exact original parent CLI execution gate required')
exec(compile(ast.fix_missing_locations(_cli_v3), __file__, 'exec'), globals())


if __name__ == '__main__': main()
