"""One exact PP1 binding, original #5/24 seeds and two Docker slots."""
import ast
import inspect
import os
from types import FunctionType

import launch_fresh_grounded_K6_updated_task5_24_parent_v1 as _collector_source_PP1
for name, value in _collector_source_PP1.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
for name, value in _collector_source_PP1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _collector_source_PP1.__dict__:
        bound = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        bound.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = bound
import native_current_policy_geometry_dispatch_v1 as c
import single5090_native_policy_geometry_v1 as geometry
import single5090_native_policy_export_reader_v2 as export_reader
import single5090_native_K6_launch_chain_gate_v1 as gate
import launch_fresh_grounded_K6_updated_parent_v1 as _qualified_source_PP1
policy_verify = c
PACKET = gate.PACKET
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_PP1_task5_24_v1.py'
RUNNER = LAB / 'adapters/fresh_grounded_K6_capture_PP1_v1.py'


def build(args, binding):
    c.require(args.task == 'fastapi_14301' and c.train_task(args.task)[0] == 5
        and 2 <= args.iteration <= 6 and args.parallel_attempts == 2 and args.episode_seconds == 3000,
        'Exact #5 iteration2..6, one binding and original two-Docker bounds required')
    plan = c.load(PLAN)
    rows = {row['iteration']: row for row in plan['remaining_training_iterations']}
    c.require(args.seed_base == rows[args.iteration]['seeds'][0], 'Original six-seed plan required')
    c.validate_binding(binding)
    c.require(binding['schema_version'] == 2 and binding['policy']['version'] != 'base'
        and re.fullmatch(r'RESUMHEADPP1[A-Z0-9]{1,48}', Path(binding['acting']['artifact_root']).name)
        and binding['acting']['artifact_root'] != binding['summary']['artifact_root'],
        'One explicit updated PP1 actor and separate frozen compactor required')
    manifest = _generic_build(args, binding)
    for row in manifest['episodes']:
        argv = row['argv']
        c.require(argv[argv.index('--max-steps') + 1] == '24'
            and argv[argv.index('--compaction-threshold') + 1] == '24576', 'Original source bounds changed')
        argv[argv.index('--compaction-threshold') + 1] = '8192'
    req = manifest['resource_request']
    c.require((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots'])
        == (9840, 20, 6, 2), 'Original collector resources required')
    manifest.update(training_iteration=args.iteration, optimizer_updates_counted_separately=True,
        zero_variance_iteration_preserves_policy_checkpoint=True, maximum_calls=24, compaction_threshold=8192,
        prespecified_six_seeds=rows[args.iteration]['seeds'], prespecified_remaining_iteration_plan=str(PLAN),
        prespecified_remaining_iteration_plan_sha256=c.sha(PLAN), every_original_attempt_retained=True,
        first_actual_cycle_required_before_updated_generation=True, original_failed_collections_preserved=True,
        timeout_attempts_assigned_rewards=False, source_graph_stable_across_remaining_updates=True,
        current_density_basis=adapter.BASIS, current_head_capture_required=True,
        policy_unchanged_single_update_required=True, native_policy_geometry=geometry.GEOMETRY,
        actor_binding_count=1, actor_pool_enabled=False,
        first_actual_cycle=getattr(args, 'first_cycle', None),
        independent_launch_review=getattr(args, 'launch_review', None),
        independent_learner_review=getattr(args, 'learner_review', None))
    c.require([row['seed'] for row in manifest['episodes']] == rows[args.iteration]['seeds'], 'All six original seeds required')
    return manifest


_tree_PP1 = ast.parse(inspect.getsource(_qualified_source_PP1.qualified_updated_call))
_counts_PP1 = {'receipts': 0, 'ranks': 0}
for node in ast.walk(_tree_PP1):
    if isinstance(node, ast.Constant) and node.value == 'all3PP_selected_nonzero_adapter_receipts':
        node.value = 'allPP1_policy_receipts'; _counts_PP1['receipts'] += 1
    if isinstance(node, ast.Compare) and ast.unparse(node) == "sorted((row['pp_rank'] for row in all_pp)) == [0, 1, 2]":
        node.comparators[0] = ast.List(elts=[ast.Constant(0)], ctx=ast.Load()); _counts_PP1['ranks'] += 1
c.require(_counts_PP1 == {'receipts': 1, 'ranks': 1}, 'Exact original selected-adapter qualification boundary required')
exec(compile(ast.fix_missing_locations(_tree_PP1), __file__, 'exec'), globals())


def cpu_updated_ready(manifest):
    import torch
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(), 'CPU-only saved proof required')
    binding = manifest['binding']
    c.validate_binding(binding)
    actor_manifest = c.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
    identity = export_reader.verify_actual_export(actor_manifest['current_head_capture'])
    c.require(0 < identity['updates_completed'] <= manifest['iteration'] - 1,
        'Actual update history must precede this fresh training iteration')
    pins = {str((Path(identity['path']) / name).relative_to(ROOT)): c.sha(Path(identity['path']) / name)
        for name in adapter.FILES}
    verified = qualified_updated_call(binding, pins)
    c.require(not torch.cuda.is_initialized(), 'Saved qualification initialized CUDA')
    return {'status': 'saved_updated_export_and_PP1_current_head_pass', 'source_sha256': pins,
        'strict_current_native_vs_behavior': verified['strict_current_native_vs_behavior'],
        'verified_optimizer_updates': identity['updates_completed'], 'training_iteration': manifest['iteration'],
        'zero_variance_iterations_permitted': True, 'CUDA_initialized': False, 'HTTP_requests': 0, 'optimizer_admission': False}


def _updated_cpu_gate(manifest):
    result = subprocess.run([str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__)), '--cpu-updated-ready'],
        input=json.dumps(manifest), text=True, capture_output=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Saved PP1 qualification failed: ' + result.stderr)
    row = json.loads(result.stdout)
    c.require(row['status'] == 'saved_updated_export_and_PP1_current_head_pass'
        and row['CUDA_initialized'] is False and row['HTTP_requests'] == 0, 'Exact CPU-only PP1 proof required')
    for relative, digest in row['source_sha256'].items(): c.require(c.sha(ROOT / relative) == digest, 'PP1 proof changed')
    return row


def bind_live(manifest, binding_path):
    gate.current_model()
    c.require(Path(manifest['model_receipt']) == gate.MODEL_RECEIPT, 'Current-boot3 model receipt required')
    gate.launch_review(manifest['independent_launch_review'])
    gate.learner_review(manifest['independent_learner_review'])
    cycle = gate.first_cycle_gate(manifest['first_actual_cycle'])
    pins = _generic_bind_live(manifest, binding_path)
    binding = manifest['binding']; actor = binding['acting']; artifact = Path(actor['artifact_root'])
    actor_manifest = c.load(artifact / 'manifest.json')
    c.require(actor_manifest['actor_manifest_kind'] == 'single5090_native_current_head_actor_v1'
        and actor_manifest['native_policy_geometry'] == geometry.GEOMETRY
        and actor_manifest['id'] == artifact.name and actor_manifest['unit'] == actor['unit']
        and actor_manifest['resource_request']['timeout_seconds'] == 12000
        and actor_manifest['current_checkpoint_full_hash_and_identity'] == gate.current_model(), 'Exact current PP1 parent required')
    for path in (LAB / 'orchestration/single5090_native_policy_actor_parent_v2.py', gate.MODEL_RECEIPT, FINISH_SOURCE):
        c.require(actor_manifest['source_sha256'].get(str(path.relative_to(ROOT))) == c.sha(path), 'Actual PP1 actor source changed')
    config = actor_manifest['current_head_capture']
    c.require((config['policy_version'], config['policy_alias'], config['policy_checkpoint']) ==
        (binding['policy']['version'], binding['policy']['alias'], binding['policy']['checkpoint']), 'Exact acting checkpoint required')
    worker = actor['workers'][0]
    path = artifact / 'imports' / ('scheduler-finish-%d.json' % worker['pid'])
    row = c.load(path)
    c.require(row['event'] == 'scheduler_finish_wrapper_installed' and row['pid'] == worker['pid']
        and row['invocation_id'] == actor['original_service_owner']['invocation_id']
        and row['actor_manifest_sha256'] == c.sha(artifact / 'manifest.json')
        and row['source_sha256'] == actor_manifest['source_sha256']
        and row['original_before'] == {'module': 'single5090_native_resident_v1', 'name': 'before_updated_request'}
        and row['original_after'] == {'module': 'single5090_native_resident_v1', 'name': 'after_updated_request'}
        and row['admitted_request_finish_unchanged'] is True and row['never_admitted_finish_density_qualified'] is False,
        'Actual PP1 selected-adapter lifecycle and scheduler-only cancel proof required')
    pins[str(path.relative_to(ROOT))] = c.sha(path)
    frozen_root = Path(binding['summary']['artifact_root'])
    frozen = c.load(frozen_root / 'manifest.json'); argv = c.load(frozen_root / 'server_config.json')['argv']
    c.require(frozen['actor_manifest_kind'] == 'resum_frozen_compactor_actor_v1' and frozen.get('frozen_policy') is True
        and frozen.get('current_head_capture_enabled') is False and 'current_head_capture' not in frozen
        and '--lora-modules' not in argv and frozen['source_sha256'].get(str(gate.MODEL_RECEIPT.relative_to(ROOT)))
        == gate.MODEL_RECEIPT_SHA, 'Original adapter-free current-boot frozen compactor required')
    c.require(frozen['resource_request']['host_ram_peak_gib_estimate'] in (48, 64), 'Explicit frozen memory reservation required')
    if frozen['resource_request']['host_ram_peak_gib_estimate'] == 48:
        import resume_frozen_compactor_actor_parent_v3 as frozen48
        frozen48.host_highwater_gate(frozen['actual_PP3_host_highwater'], frozen['actor_argv'])
    pins.update(_updated_cpu_gate(manifest)['source_sha256'])
    for spec in (manifest['first_actual_cycle'], manifest['independent_launch_review'], manifest['independent_learner_review']):
        pins.update(gate.pinned(spec))
    pins.update(cycle['source_and_raw_proofs'])
    return pins


def source_pins():
    pins = gate.source_pins()
    for path in (Path(__file__), Path(_collector_source_PP1.__file__), ENTRY, RUNNER, PLAN):
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    return dict(sorted(pins.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--binding', type=Path); parser.add_argument('--model-receipt', type=Path, default=gate.MODEL_RECEIPT)
    parser.add_argument('--id', default='FRESHHEADPP1FASTAPI5ITER2')
    parser.add_argument('--iteration', type=int, choices=range(2, 7), default=2)
    parser.add_argument('--task', default='fastapi_14301'); parser.add_argument('--seed-base', type=int, default=2026100490)
    parser.add_argument('--parallel-attempts', type=int, choices=(2,), default=2)
    parser.add_argument('--episode-seconds', type=int, choices=(3000,), default=3000)
    for name in ('first-cycle', 'launch-review', 'learner-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('first_cycle', 'launch_review', 'learner_review'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit input path and SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    if args.binding is None:
        c.require(not args.execute, 'One actual PP1 binding required')
        print(json.dumps({'status': 'CPU_dry_actual_PP1_binding_and_first_cycle_required', 'rollouts': 6,
            'maximum_calls': 24, 'actor_binding_count': 1, 'parallel_attempts': 2, 'launch_performed': False})); return
    binding_path = args.binding.resolve(); c.require(binding_path.is_relative_to(ROOT), 'Workspace binding required')
    manifest = build(args, c.load(binding_path))
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest, 'optimizer_admission': False})); return
    packet = parent.parent.checked(PACKET, args.packet_sha or '')
    c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False, 'Exact launch-chain CPU packet required')
    parent.parent.verify_pins(packet['source_sha256'])
    pins = {**packet['source_sha256'], **bind_live(manifest, binding_path), str(PACKET.relative_to(ROOT)): c.sha(PACKET)}
    resources = parent.resource_preflight([manifest])
    owner = parent.launch(manifest, pins, resources, callback=lambda owned: apply_bounds(manifest, owned),
        allowed=[manifest['command'][2:]])
    print(json.dumps({'launched_once': True, 'collector_owner': owner, 'iteration': args.iteration,
        'rollouts': 6, 'parallel_attempts': 2, 'actor_binding_count': 1, 'optimizer_admission': False}), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']:
        print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else: main()
