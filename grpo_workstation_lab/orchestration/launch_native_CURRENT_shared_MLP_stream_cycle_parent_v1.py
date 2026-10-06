"""ROOT-only controlled P4/group5 pair; default dry and original whole fallback."""
import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
from types import FunctionType, SimpleNamespace

import launch_resum_native_K6_update_parent_v4 as original

globals().update({k: v for k, v in vars(original).items() if not k.startswith('__')})
for _name, _value in vars(original).items():
    if isinstance(_value, FunctionType) and _value.__globals__ is vars(original):
        _bound = FunctionType(_value.__code__, globals(), _value.__name__, _value.__defaults__, _value.__closure__)
        _bound.__kwdefaults__ = _value.__kwdefaults__
        globals()[_name] = _bound

PACKET = G / 'reports/native_CURRENT_shared_MLP_stream_v1_CPU_candidate.json'
PARENT_PACKET = G / 'reports/native_CURRENT_shared_MLP_stream_parent_v1_CPU_readiness.json'
LEARNER = G / 'adapters/native_CURRENT_shared_MLP_stream_update_v1.py'
IDENTITIES = {'baseline': ('RESUMNATIVEK6UPDATECURRENTBASE1', 29837),
    'candidate': ('RESUMNATIVEK6UPDATECURRENTFAST1', 29838)}
CONTROL = None
PORT = None


def record_link(path, value):
    raw = (json.dumps(value, sort_keys=True, indent=2) + '\n').encode()
    return {'path': str(path), 'sha256': hashlib.sha256(raw).hexdigest()}


def execution_review():
    spec = CONTROL['independent_controlled_source_review']
    review = c.checked(Path(spec['path']), spec['sha256'])
    packet = c.load(PACKET)
    c.require(review.get('independent_review') is True and review['status'] in ('pass', 'pass_CPU_source_scope_only')
        and review['source_sha256'] == packet['source_sha256']
        and review['reviewed_packet'] == link(PACKET), 'Exact independent CURRENT source review required')
    return {'kind': 'resum_grpo_training_native_value_v6_source_review', 'status': 'pass',
        'source_sha256': packet['source_sha256'], 'independent_controlled_source_review': spec,
        'GPU_runtime_review_claim': False, 'production_admission': False}


def cpu_ready(spec):
    sys.path.insert(0, str(G / 'adapters'))
    import native_CURRENT_shared_MLP_stream_runtime_v1 as runtime
    values = dict(spec)
    manifest = values.pop('controlled_manifest')
    selected = values.pop('selected')
    args = SimpleNamespace(**values)
    for name in ('rollouts', 'provenance', 'native_current_values', 'output', 'resume',
                 'resume_compatibility', 'runtime_manifest'):
        value = getattr(args, name)
        setattr(args, name, None if value is None else Path(value).resolve())
    ready = runtime.parent_cpu_ready(args, manifest, selected, runtime.ORIGINAL_GATE)
    earned = runtime.earned_gate(runtime.ORIGINAL_GATE)['actual_original_CPU_ready']
    return {**ready, 'gate': earned['gate'], 'status': earned['status']}


_build_tree = copy.deepcopy(original._build_tree_v4)
_build_tree.body[0].name = '_current_build'
_changes = {'spec': 0, 'argv': 0, 'port_int': 0, 'port_arg': 0}
class _Ports(ast.NodeTransformer):
    def visit_Constant(self, node):
        if type(node.value) is int and node.value == 29798:
            _changes['port_int'] += 1
            return ast.Name('PORT', ast.Load())
        if node.value == '--master-port=29798':
            _changes['port_arg'] += 1
            return ast.BinOp(ast.Constant('--master-port='), ast.Add(),
                ast.Call(ast.Name('str', ast.Load()), [ast.Name('PORT', ast.Load())], []))
        return node
_build_tree = _Ports().visit(_build_tree)
for _index, _node in reversed(list(enumerate(_build_tree.body[0].body))):
    if isinstance(_node, ast.Assign) and ast.unparse(_node).startswith('spec = {'):
        _build_tree.body[0].body[_index + 1:_index + 1] = ast.parse("spec.update(controlled_arm=args.controlled_arm, runtime_manifest=str(artifact / 'manifest.json'), controlled_manifest=CONTROL, selected=args.selected)").body
        _changes['spec'] += 1
    if isinstance(_node, ast.Assign) and ast.unparse(_node).startswith('worker = ['):
        _build_tree.body[0].body[_index:_index] = ast.parse("command.extend(['--execute', '--controlled-arm', args.controlled_arm, '--runtime-manifest', str(artifact / 'manifest.json')])").body
        _changes['argv'] += 1
c.require(_changes == {'spec': 1, 'argv': 1, 'port_int': 2, 'port_arg': 1}, 'Exact original build seams required: ' + str(_changes))
exec(compile(ast.fix_missing_locations(_build_tree), __file__, 'exec'), globals())
_outer_build = FunctionType(original.build.__code__, globals(), argdefs=original.build.__defaults__)


def original_dispatch():
    sys.path.insert(0, str(G / 'adapters'))
    from native_CURRENT_shared_MLP_stream_update_v1 import require_original_flags
    require_original_flags()
    argv = []
    index = 1
    while index < len(sys.argv):
        word = sys.argv[index]
        if word in ('--controlled-arm', '--runtime-manifest'):
            index += 2; continue
        if word == '--parent-packet-sha':
            argv.extend([word, p.sha(original.PARENT_PACKET)]); index += 2; continue
        argv.append(word); index += 1
    os.execvpe('/usr/bin/python3', ['/usr/bin/python3', str(Path(original.__file__)), *argv], os.environ.copy())


def build(args):
    global CONTROL, PORT, REGISTRY, PACKET_SHA, _build_v4
    if args.controlled_arm is None:
        if args.execute: original_dispatch()
        return None, {'status': 'CPU_dry_original_parent_dispatch', 'GPU_actions': 0, 'launch_admitted': False}
    identity, PORT = IDENTITIES[args.controlled_arm]
    c.require(args.id == identity, 'One exact controlled arm namespace required')
    if not all((args.rollouts, args.provenance, args.runtime_manifest)):
        c.require(not args.execute, 'Exact controlled recipe and original inputs required')
        return None, {'status': 'CPU_dry_controlled_CURRENT_source_and_original_gate_required',
            'GPU_actions': 0, 'launch_admitted': False, 'physical_gpu_indices': list(range(6)), 'port': PORT}
    sys.path.insert(0, str(G / 'adapters'))
    import native_CURRENT_shared_MLP_stream_update_v1 as entry
    args.selected = entry.selection(args)
    eligible = (args.selected['changed_runtime_enabled'] and args.policy_version == 'native-p4'
        and args.next_policy_version == 'native-p5-controlled-proof' and args.resume_compatibility is None)
    if not eligible:
        if args.execute: original_dispatch()
        return None, {**args.selected, 'status': 'CPU_original_parent_fallback_required', 'GPU_actions': 0, 'launch_admitted': False}
    artifact = G / 'experiments' / identity
    recipe = c.load(args.runtime_manifest)
    protected = {'resource_request', 'command', 'coordinator_command', 'shared_gpu_builder_command',
        'id', 'unit', 'source_sha256', 'runtime_contract', 'optimizer_steps_authorized',
        'source_graph_stable_across_six_updates', 'every_original_attempt_call_action_retained',
        'original_resume_compatibility', 'earned_original_CPU_gate', 'controlled_arm',
        'shared_backing_ready_path', 'cache_owner_expectation', 'cache_resource_bounds',
        'shared_native_prepared_GPU_builder_authorized', 'changed_profile32768_qualified'}
    c.require(not (set(recipe) & protected), 'Recipe cannot replace original resources/command/source/runtime')
    fixed = {'kind': 'native_CURRENT_shared_MLP_stream_controlled_cycle_v1', 'production_admission': False,
        'campaign_counter_mutations': 0, 'new_rollouts': 0, 'comparison_tolerance': None,
        'admission_registry': str(artifact / 'control_current_admissions_v1.json')}
    for key, value in fixed.items():
        c.require(key not in recipe or recipe[key] == value, 'Controlled fixed field differs: ' + key)
    CONTROL = {**recipe, **fixed, 'resource_request': {'artifact_root': str(artifact)}}
    REGISTRY = Path(CONTROL['admission_registry'])
    PACKET_SHA = p.sha(PACKET)
    _build_v4 = _current_build
    manifest, ready = _outer_build(args)
    if manifest is None: return manifest, ready
    c.require(ready['updates_before'] == 4 and ready['CUDA_initialized'] is False, 'Actual original P4 CPU gate required')
    compatibility = ready['original_resume_compatibility_payload']
    manifest.update(recipe)
    manifest.update(fixed)
    manifest['resource_request'] = {**manifest['resource_request'], 'ports': [PORT]}
    manifest['runtime_contract'] = ready['runtime_contract']
    manifest['source_sha256'] = {**c.load(PACKET)['source_sha256'], **manifest['source_sha256']}
    manifest['original_resume_compatibility'] = record_link(artifact / 'original_resume_compatibility_v1.json', compatibility)
    manifest['earned_original_CPU_gate'] = ready['earned_original_CPU_gate']
    manifest['controlled_arm'] = args.controlled_arm
    manifest['same_group_reuse'] = True
    manifest['diagnostic_reuse_same_original_group'] = True
    manifest['source_graph_stable_across_six_updates'] = False
    manifest['fresh_execution_profile'] = 'separate_ROOT_original_factory25_storage_COMMON_no_shared_backing'
    manifest['changed_profile32768_qualified'] = False
    manifest['command'].insert(manifest['command'].index('/usr/bin/python3'), 'CUBLAS_WORKSPACE_CONFIG=:4096:8')
    manifest['coordinator_command'] = manifest['command'][manifest['command'].index('/usr/bin/python3'):]
    if args.controlled_arm == 'candidate':
        manifest['shared_backing_ready_path'] = str(artifact / 'shared_backing_ready_v1.json')
        manifest['shared_gpu_builder_command'] = [str(R / 'benchmarks/.venv/bin/python'),
            str(Path(__file__)), '--build-packed', str(artifact / 'manifest.json')]
        manifest['shared_native_prepared_GPU_builder_authorized'] = True
        manifest['cache_resource_bounds'] = {'peak_budget_bytes': 160 * 2**30, 'host_reserve_bytes': 32 * 2**30}
        manifest['cache_owner_expectation'] = {'unit': manifest['unit'], 'artifact_root': str(artifact)}
    manifest['source_sha256'][str(args.runtime_manifest.resolve().relative_to(R))] = p.sha(args.runtime_manifest)
    for ref in (manifest['independent_controlled_source_review'], manifest['earned_original_CPU_gate']):
        manifest['source_sha256'][str(Path(ref['path']).relative_to(R))] = ref['sha256']
    if args.controlled_arm == 'candidate': candidate_source_gate(manifest)
    return manifest, ready


def candidate_source_gate(manifest):
    import native_CURRENT_shared_MLP_stream_runtime_v1 as runtime
    import BASE_shared_host_MLP_stream_cycle_common_v1 as common
    qualified = c.checked(Path(manifest['actual_BASE_cycle_qualification']['path']),
        manifest['actual_BASE_cycle_qualification']['sha256'])
    c.require(manifest['actual_BASE_cycle_qualification'] == runtime.BASE_QUALIFICATION
        and qualified['actual_BASE_full144_correctness_qualified'] is True,
        'Exact earned BASE storage/stream proof required; CURRENT remains unqualified')
    common.stream_runtime_gates(manifest); common.mlp_runtime_gates(manifest)
    closure_ref = manifest['original_CURRENT_baseline_closure']
    closure = c.checked(Path(closure_ref['path']), closure_ref['sha256'])
    c.require(closure['kind'] == 'ROOT_actual_CURRENT_baseline_before_candidate_v1'
        and closure['status'] == 'pass' and closure['original_worker_epoch_gone'] is True
        and closure['selected_GPU_apps_absent'] is True and closure['raw_gradients_rehashed'] is True
        and set(closure['all6_preclip']) == set(map(str, range(6))),
        'Actual closed original CURRENT baseline required before candidate resources')
    for ref in (manifest['shared_backing_plan'], manifest['actual_BASE_cycle_qualification'],
            closure_ref, closure['closure_helper']):
        c.checked(Path(ref['path']), ref['sha256'])
        manifest['source_sha256'][str(Path(ref['path']).relative_to(R))] = ref['sha256']


_execute_tree = copy.deepcopy(original._execution_v4)
_execute_tree.body[0].name = '_current_execute'
_counts = {'publish': 0, 'registry': 0, 'allowed': 0}
for _node in ast.walk(_execute_tree):
    if isinstance(_node, ast.If) and ast.unparse(_node.test) == 'REGISTRY.exists()':
        _node.test = ast.Constant(False); _counts['registry'] += 1
    if isinstance(_node, ast.Call) and ast.unparse(_node.func) == 'c.launch_owned':
        _node.args[3] = ast.parse('controlled_allowed(manifest, worker, command)', mode='eval').body; _counts['allowed'] += 1
for _index, _node in enumerate(_execute_tree.body[0].body):
    if isinstance(_node, ast.Expr) and ast.unparse(_node).startswith("p.create(artifact / 'manifest.json'"):
        _execute_tree.body[0].body[_index + 1:_index + 1] = ast.parse("p.create(Path(manifest['original_resume_compatibility']['path']), ready['original_resume_compatibility_payload'])").body
        _counts['publish'] += 1; break
c.require(_counts == {'publish': 1, 'registry': 1, 'allowed': 1}, 'Exact original execution seams required')
exec(compile(ast.fix_missing_locations(_execute_tree), __file__, 'exec'), globals())
_execute_v4 = _current_execute
_outer_execute = FunctionType(original.execute.__code__, globals(), argdefs=original.execute.__defaults__)


def controlled_allowed(manifest, worker, command):
    allowed = [worker, command, [str(R / 'benchmarks/.venv/bin/python'), *command]]
    if manifest['controlled_arm'] == 'candidate': allowed.append(manifest['shared_gpu_builder_command'])
    return allowed


def execute(manifest, ready):
    global CONTROL, REGISTRY
    CONTROL = manifest; REGISTRY = Path(manifest['admission_registry'])
    c.require(not REGISTRY.exists(), 'Fresh create-only controlled registry required before live gate')
    execution_review()
    return _outer_execute(manifest, ready)


_release_tree = ast.parse(inspect.getsource(original.release_worker))
_release_tree.body[0].name = '_released'
_last = _release_tree.body[0].body[-1]
c.require(isinstance(_last, ast.Expr) and ast.unparse(_last).startswith('os.execvpe('), 'Exact original release endpoint required')
_release_tree.body[0].body[-1] = ast.parse('dispatch_released(manifest, command)').body[0]
exec(compile(ast.fix_missing_locations(_release_tree), __file__, 'exec'), globals())


def release_worker(artifact, command):
    global REGISTRY
    REGISTRY = artifact / 'control_current_admissions_v1.json'
    return _released(artifact, command)


def dispatch_released(manifest, command):
    if manifest['controlled_arm'] == 'baseline':
        os.execvpe(command[0], command, os.environ.copy())
    return candidate_coordinator(manifest, command)


def build_packed(path):
    import launch_BASE_shared_host_cycle_parent_v1 as frozen
    manifest = c.load(path)
    c.require(manifest['controlled_arm'] == 'candidate', 'Only owned candidate frozen builder admitted')
    c.verify_pins(manifest['source_sha256'])
    return frozen.build_packed(path)


def candidate_coordinator(manifest, command):
    import launch_BASE_shared_host_cycle_parent_v1 as frozen
    import shared_frozen_native_provider_v1 as provider
    from shared_frozen_memfd_backing_v2 import FrozenMemfdBacking
    artifact = Path(manifest['resource_request']['artifact_root'])
    owner = c.load(artifact / 'parent_owned_v1.json')
    c.require(owner['main_pid'] == os.getpid(), 'Original released MainPID must own the backing')
    plan = c.checked(Path(manifest['shared_backing_plan']['path']), manifest['shared_backing_plan']['sha256'])
    backing = FrozenMemfdBacking(plan['lengths'], plan['layout'])
    try:
        fd_links = {}
        for region in ('dense', 'packed'):
            fd = backing.fileno(region); info = os.fstat(fd)
            fd_links[region] = {'path': f'/proc/{os.getpid()}/fd/{fd}', 'fstat': [info.st_dev, info.st_ino, info.st_size]}
        p.create(artifact / 'shared_backing_creator_fds_v1.json', {'owner': owner, 'fd_links': fd_links})
        builder = frozen.start_child(manifest['shared_gpu_builder_command'], manifest, builder=True)
        dense = provider.build_dense_creator(backing, plan, provider.native.BASE)
        p.create(artifact / 'shared_dense_build_v1.json', {'kind': 'shared_frozen_native_dense_build_v1',
            'source_sha256': manifest['source_sha256'], 'owner': owner, 'plan': manifest['shared_backing_plan'],
            'creator': frozen.creator_row(), 'raw_hashes': dense})
        frozen.wait_child(builder, manifest); backing.seal()
        p.create(Path(manifest['shared_backing_ready_path']), {'kind': 'shared_frozen_native_backing_READY_v1',
            'source_sha256': manifest['source_sha256'], 'owner': owner, 'plan': manifest['shared_backing_plan'],
            'fd_links': fd_links, 'all_four_seals': True,
            'build_receipts': {'dense': link(artifact / 'shared_dense_build_v1.json'), 'packed': link(artifact / 'shared_packed_build_v1.json')}})
        frozen.run_child(command, manifest)
    finally:
        cleanup = frozen.close_owned_children(owner)
        c.require(cleanup['owned_children_gone'], 'All actual readers must exit before backing release')
        backing.close()
        p.create(artifact / 'shared_backing_released_after_update_v1.json', {'owner': owner,
            'owned_children_gone': True, 'fresh_profile': manifest['fresh_execution_profile']})


_cli = copy.deepcopy(original._cli_v4)
_added = 0
for _index, _node in enumerate(_cli.body[0].body):
    if isinstance(_node, ast.Assign) and ast.unparse(_node).startswith('args = parser.parse_args('):
        _cli.body[0].body[_index:_index] = ast.parse("parser.add_argument('--controlled-arm', choices=('baseline','candidate'))\nparser.add_argument('--runtime-manifest', type=Path)\nparser.add_argument('--build-packed', type=Path)").body
        _added += 1; break
for _index, _node in enumerate(_cli.body[0].body):
    if isinstance(_node, ast.If) and ast.unparse(_node.test) == 'args.cpu_ready':
        _cli.body[0].body[_index:_index] = ast.parse("if args.build_packed:\n    build_packed(args.build_packed.resolve())\n    return").body
        break
c.require(_added == 1, 'One original CLI parse boundary required')
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())

if __name__ == '__main__': main()
