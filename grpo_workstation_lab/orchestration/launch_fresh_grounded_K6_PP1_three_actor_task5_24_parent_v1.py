"""Three actual PP1 owners, three disjoint queues and three bounded Docker slots."""
import copy
from types import FunctionType, SimpleNamespace

import launch_fresh_grounded_K6_PP1_task5_24_parent_v1 as single
for name, value in single.__dict__.items():
    if not name.startswith('__'): globals()[name] = value
import PP1_three_actor_binding_v1 as multi
import PP1_three_actor_K6_gate_v1 as gate
import single5090_native_policy_export_reader_v3 as export_reader
import launch_PP1_three_actor_parallel_support_v1 as parent

PACKET = gate.PACKET
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_PP1_three_actor_task5_24_v1.py'
RUNNER = LAB / 'adapters/fresh_grounded_K6_capture_PP1_three_actor_v1.py'


def build(args, bundle):
    multi.validate_bundle(bundle)
    c.require(args.parallel_attempts == 3, 'Exactly three disjoint actor queues required')
    draft = SimpleNamespace(**{**vars(args), 'parallel_attempts': 2})
    manifest = single.build(draft, bundle['actors'][0])
    del manifest['binding']
    manifest.update(kind='fresh_grounded_PP1_three_actor_K6_parent_v1', actor_binding_bundle=copy.deepcopy(bundle),
        actor_binding_count=3, actor_pool_enabled=True, attempt_actor_indices=list(multi.ASSIGNMENT),
        actor_queues=[[0, 3], [1, 4], [2, 5]], parallel_attempts=3,
        independent_launch_review=args.launch_review, original_single_launch_review=args.single_launch_review)
    manifest['command'][3] = str(ENTRY)
    req = manifest['resource_request']; req.update(host_ram_peak_gib_estimate=28, cpu_threads=8, docker_slots=3)
    c.require(req['timeout_seconds'] == 9840, 'Original complete six-attempt maximum budget retained')
    for row in manifest['episodes']:
        index = row['attempt_index']; binding = multi.attempt_binding(bundle, index)
        row.update(acting_actor_index=multi.ASSIGNMENT[index], acting_binding_sha256=multi.binding_sha(binding))
        row['argv'][1] = str(RUNNER)
        row['argv'][row['argv'].index('--base-url') + 1] = binding['acting']['base_url']
        row['argv'][row['argv'].index('--server-config') + 1] = str(Path(binding['acting']['artifact_root']) / 'server_config.json')
    return manifest


def cpu_updated_ready(manifest):
    import torch
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(), 'Saved CPU proofs only')
    multi.validate_bundle(manifest['actor_binding_bundle'])
    results, pins = [], {}
    for binding in manifest['actor_binding_bundle']['actors']:
        actor = c.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
        identity = export_reader.verify_actual_export(actor['current_head_capture'])
        c.require(0 < identity['updates_completed'] <= manifest['iteration'] - 1, 'Actual preceding export required')
        current = {str((Path(identity['path']) / name).relative_to(ROOT)): c.sha(Path(identity['path']) / name) for name in adapter.FILES}
        verified = single.qualified_updated_call(binding, current)
        results.append({'acting_binding_sha256': multi.binding_sha(binding), 'verified_optimizer_updates': identity['updates_completed'],
            'strict_current_native_vs_behavior': verified['strict_current_native_vs_behavior']})
        pins.update(current)
    c.require(not torch.cuda.is_initialized(), 'Saved proof check initialized CUDA')
    return {'status': 'saved_three_actual_PP1_exports_and_original_HTTP_pass', 'actor_count': 3, 'actors': results,
        'source_sha256': pins, 'CUDA_initialized': False, 'HTTP_requests': 0, 'optimizer_admission': False}


def _updated_cpu_gate(manifest):
    result = subprocess.run([str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__)), '--cpu-updated-ready'],
        input=json.dumps(manifest), text=True, capture_output=True, timeout=360,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Saved three-owner proof failed: ' + result.stderr)
    row = json.loads(result.stdout)
    c.require(row['status'] == 'saved_three_actual_PP1_exports_and_original_HTTP_pass' and row['actor_count'] == 3
        and row['CUDA_initialized'] is False and row['HTTP_requests'] == 0, 'All three original native proofs required')
    return row


def bind_live(manifest, bundle_path):
    gate.current_model(); gate.launch_review(manifest['independent_launch_review'])
    gate.prior.launch_review(manifest['original_single_launch_review'])
    gate.learner_review(manifest['independent_learner_review'])
    cycle = gate.first_cycle_gate(manifest['first_actual_cycle'])
    admission = gate.actual_capacity_bundle(manifest['actor_binding_bundle'])
    pins = {**admission['source_sha256'], **gate.pinned({'path': str(bundle_path), 'sha256': c.sha(bundle_path)})}
    # Reuse every original scheduler, frozen, source, live-owner and endpoint check per actual owner.
    # The updated export/readout above is the only changed policy-kind boundary.
    namespace = {**single.__dict__, 'export_reader': export_reader,
        '_updated_cpu_gate': lambda local: {'source_sha256': {}}, 'gate': gate.prior}
    verify_owner = FunctionType(single.bind_live.__code__, namespace)
    for binding in manifest['actor_binding_bundle']['actors']:
        for name in ('acting', 'summary'):
            c.require(c.load(binding[name]['owner_path']) == binding[name]['original_service_owner'], 'Immutable bundle owner changed')
        local = {**manifest, 'binding': binding, 'independent_launch_review': manifest['original_single_launch_review']}
        pins.update(verify_owner(local, bundle_path))
    pins.update(_updated_cpu_gate(manifest)['source_sha256'])
    pins.update(cycle['source_and_raw_proofs'])
    for spec in (manifest['independent_launch_review'], manifest['original_single_launch_review'], manifest['independent_learner_review'], manifest['first_actual_cycle']):
        pins.update(gate.pinned(spec))
    manifest['actual_three_owner_capacity_admission'] = {key: value for key, value in admission.items() if key != 'source_sha256'}
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    parser.add_argument('--bindings', type=Path); parser.add_argument('--model-receipt', type=Path, default=gate.MODEL_RECEIPT)
    parser.add_argument('--id', default='FRESHHEADPP1THREEFASTAPI5ITER2')
    parser.add_argument('--iteration', type=int, choices=range(2, 7), default=2)
    parser.add_argument('--task', default='fastapi_14301'); parser.add_argument('--seed-base', type=int, default=2026100490)
    parser.add_argument('--parallel-attempts', type=int, choices=(3,), default=3)
    parser.add_argument('--episode-seconds', type=int, choices=(3000,), default=3000)
    for name in ('first-cycle', 'launch-review', 'learner-review', 'single-launch-review'):
        parser.add_argument('--' + name, type=Path); parser.add_argument('--' + name + '-sha')
    args = parser.parse_args()
    for name in ('first_cycle', 'launch_review', 'learner_review', 'single_launch_review'):
        path, digest = getattr(args, name), getattr(args, name + '_sha')
        c.require((path is None) == (digest is None), 'Explicit path and SHA must be paired')
        setattr(args, name, None if path is None else {'path': str(path.resolve()), 'sha256': digest})
    if args.bindings is None:
        c.require(not args.execute, 'Three actual PP1 owner bindings required')
        print(json.dumps({'status': 'CPU_dry_three_actual_PP1_owners_capacity48_first_cycle_required',
            'rollouts': 6, 'actor_queues': [[0, 3], [1, 4], [2, 5]], 'docker_slots': 3,
            'aggregate_host_RAM_GiB': 220, 'launch_performed': False})); return
    path = args.bindings.resolve(); c.require(path.is_relative_to(ROOT), 'Workspace immutable bundle required')
    manifest = build(args, c.load(path))
    if not args.execute:
        print(json.dumps({'status': 'CPU_dry_no_actions', 'manifest': manifest, 'optimizer_admission': False})); return
    packet = parent.parent.checked(PACKET, args.packet_sha or '')
    c.require(packet['CPU_checks_status'] == 'pass' and packet['CUDA_initialized'] is False, 'Exact CPU packet required')
    parent.parent.verify_pins(packet['source_sha256'])
    pins = {**packet['source_sha256'], **bind_live(manifest, path), str(PACKET.relative_to(ROOT)): c.sha(PACKET)}
    manifest['source_sha256'] = pins
    resources = parent.resource_preflight([manifest])
    bounded = FunctionType(single.apply_bounds.__code__, {**single.__dict__, 'parent': parent})
    owner = parent.launch(manifest, pins, resources, callback=lambda owned: bounded(manifest, owned), allowed=[manifest['command'][2:]])
    print(json.dumps({'launched_once': True, 'collector_owner': owner, 'iteration': args.iteration,
        'rollouts': 6, 'parallel_attempts': 3, 'actor_binding_count': 3, 'optimizer_admission': False}), flush=True)


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']: print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else: main()
