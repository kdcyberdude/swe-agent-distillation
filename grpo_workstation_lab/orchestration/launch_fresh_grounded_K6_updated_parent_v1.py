"""Root-only fresh K6 groups for training iterations 2..6 on verified updates."""
import ast
import inspect
import os
from types import FunctionType

import launch_fresh_grounded_K6_parent_v1 as _updated_collector_source_v1

for name, value in _updated_collector_source_v1.__dict__.items():
    if not name.startswith('__'):
        globals()[name] = value
for name, value in _updated_collector_source_v1.__dict__.items():
    if isinstance(value, FunctionType) and value.__globals__ is _updated_collector_source_v1.__dict__:
        function = FunctionType(value.__code__, globals(), value.__name__, value.__defaults__, value.__closure__)
        function.__kwdefaults__ = value.__kwdefaults__
        globals()[name] = function

import native_current_head_adapter_contract_v1 as adapter
import native_current_head_policy_verify_v1 as policy_verify

PACKET = LAB / 'reports/fresh_grounded_K6_updated_collector_v1_CPU_candidate.json'
ENTRY = LAB / 'adapters/fresh_grounded_K6_group_entry_v2.py'
UPDATED_ACTOR_PACKET = LAB / 'reports/resume_head_updated_acting_actor_parent_v2_CPU_source_candidate.json'
UPDATED_ACTOR_PACKET_SHA = '98f97ffc3ee3e820692028674903dd269ffc9ea99d293b7a9b093f7e4d5137ef'
FROZEN_COMPACTOR_PACKET = LAB / 'reports/resume_frozen_compactor_actor_parent_v1_CPU_source_candidate.json'
FROZEN_COMPACTOR_PACKET_SHA = '6b5e01d51584ab7f4d114fc3af48cb0086b7666d33233d06991d7b040f06a9e2'
FINISH_SOURCE = LAB / 'adapters/native_current_head_scheduler_finish_v1.py'
_generic_build = build
_generic_bind_live = bind_live


def build(args, binding):
    c.require(args.task == 'requests_7505' and c.train_task(args.task)[0] == 8
        and 2 <= args.iteration <= 6 and args.seed_base >= 2026100430
        and args.episode_seconds == 3000 and args.parallel_attempts == 2,
        'Fresh updated iteration 2..6, canonical #8 and observed-workload bounds required')
    c.require(binding['policy']['version'] != 'base'
        and re.fullmatch(r'RESUMHEADUPDATED[A-Z0-9]{1,48}', Path(binding['acting']['artifact_root']).name)
        and binding['acting']['artifact_root'] != binding['summary']['artifact_root'],
        'Fresh actual updated actor and independent frozen compactor required')
    manifest = _generic_build(args, binding)
    for row in manifest['episodes']:
        argv = row['argv']
        c.require(argv[argv.index('--compaction-threshold') + 1] == '24576', 'Pinned original call bounds changed')
        argv[argv.index('--compaction-threshold') + 1] = '8192'
    req = manifest['resource_request']
    c.require((req['timeout_seconds'], req['host_ram_peak_gib_estimate'], req['cpu_threads'], req['docker_slots'])
        == (9840, 20, 6, 2), 'Same prespecified updated collector resource bounds required')
    manifest.update(compaction_threshold=8192, current_density_basis=adapter.BASIS,
        current_head_capture_required=True, policy_unchanged_single_update_required=True,
        prespecified_six_seeds=list(range(args.seed_base, args.seed_base + 6)),
        timeout_attempts_assigned_rewards=False, original_failed_collections_preserved=True,
        every_original_attempt_retained=True, source_graph_stable_across_remaining_updates=True)
    return manifest


def qualified_updated_call(binding, pins):
    qualification = binding['updated_policy_current_head_qualification']
    saved = {}
    for name in ('case', 'http'):
        link = qualification[name]
        path = Path(link['path']).resolve()
        c.require(path.is_relative_to(LAB / 'experiments') and c.sha(path) == link['sha256'],
            'Actual updated warm-probe case/HTTP must remain source-pinned')
        pins[str(path.relative_to(ROOT))] = link['sha256']
        saved[name] = c.load(path)
    verified = policy_verify.verify_call(binding, saved['case'], qualification['http'])
    c.require(verified.get('verified_policy') == binding['policy']
        and verified.get('current_policy_identity_verified') is True
        and verified.get('density_basis') == adapter.BASIS
        and verified.get('policy_unchanged_single_update_required') is True
        and verified.get('forced_sampling_logprobs_used_as_current') is False
        and verified.get('original_behavior_scores_replaced') is False
        and verified['strict_current_native_vs_behavior']['strict_selected_actions_pass'] is True
        and verified['strict_current_native_vs_behavior']['thresholds_unchanged'] == {'mean_abs': .02, 'max_abs': .1}
        and verified['action_positions'] == saved['case']['action_positions']
        and len(verified['current_native_logprobs']) == len(saved['case']['generated']) > 0,
        'Actual updated selected-token head density and exact immutable policy required')
    all_pp = verified['all3PP_selected_nonzero_adapter_receipts']
    c.require(sorted(row['pp_rank'] for row in all_pp) == [0, 1, 2],
        'Actual selected adapter bytes and mapping required on every PP rank')
    for row in all_pp:
        for link in row['receipts']:
            path = Path(link['path']).resolve()
            c.require(path.is_relative_to(Path(binding['acting']['artifact_root'])) and c.sha(path) == link['sha256'],
                'Actual updated PP warm-probe receipt changed')
            pins[str(path.relative_to(ROOT))] = link['sha256']
    return verified


def cpu_updated_ready(manifest):
    """Saved proof/export verification in the framework environment; no replay."""
    import torch
    c.require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
        'Updated qualification must remain CPU only')
    binding = manifest['binding']
    actor_manifest = c.load(Path(binding['acting']['artifact_root']) / 'manifest.json')
    identity = adapter.export_identity(actor_manifest)
    c.require(identity['updates_completed'] == manifest['iteration'] - 1,
        'Fresh group iteration must follow its actual published update history')
    pins = {}
    for name in adapter.FILES:
        path = Path(identity['path']) / name
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    verified = qualified_updated_call(binding, pins)
    c.require(not torch.cuda.is_initialized(), 'CPU updated qualification initialized CUDA')
    return {'status': 'saved_updated_export_and_all3PP_current_head_pass', 'source_sha256': pins,
        'strict_current_native_vs_behavior': verified.get('strict_current_native_vs_behavior'),
        'CUDA_initialized': False, 'HTTP_requests': 0, 'optimizer_admission': False}


def _updated_cpu_gate(manifest):
    result = subprocess.run([str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__)), '--cpu-updated-ready'],
        input=json.dumps(manifest), text=True, capture_output=True, timeout=180,
        env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1',
            'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})
    c.require(result.returncode == 0, 'Saved updated export/head qualification failed: ' + result.stderr)
    proof = json.loads(result.stdout)
    c.require(proof['status'] == 'saved_updated_export_and_all3PP_current_head_pass'
        and proof['CUDA_initialized'] is False and proof['HTTP_requests'] == 0,
        'Exact CPU-only updated qualification result required')
    for relative, digest in proof['source_sha256'].items():
        c.require(c.sha(ROOT / relative) == digest, 'Saved updated CPU proof changed')
    return proof


def bind_live(manifest, binding_path):
    pins = _generic_bind_live(manifest, binding_path)
    binding = manifest['binding']
    actor = binding['acting']; artifact = Path(actor['artifact_root'])
    actor_manifest = c.load(artifact / 'manifest.json')
    summary = binding['summary']; summary_artifact = Path(summary['artifact_root'])
    compactor = c.load(summary_artifact / 'manifest.json')
    summary_argv = c.load(summary_artifact / 'server_config.json')['argv']
    c.require(re.fullmatch(r'RESUMFROZEN[A-Z0-9]{1,48}', summary_artifact.name)
        and compactor.get('actor_manifest_kind') == 'resum_frozen_compactor_actor_v1'
        and compactor['id'] == summary_artifact.name and compactor['unit'] == summary['unit']
        and compactor.get('frozen_policy') is True and compactor.get('current_head_capture_enabled') is False
        and 'current_head_capture' not in compactor and '--lora-modules' not in summary_argv,
        'Fresh frozen-base compactor namespace and unchanged adapter-free policy required')
    for relative in ('grpo_workstation_lab/orchestration/resume_frozen_compactor_actor_parent_v1.py',
        'grpo_workstation_lab/adapters/resume_frozen_compactor_activation_site_v1/sitecustomize.py'):
        c.require(compactor['source_sha256'].get(relative) == c.sha(ROOT / relative),
            'Actual frozen compactor activation source changed')
    config = actor_manifest['current_head_capture']
    expected = {'enabled': True, 'density_basis': adapter.BASIS, 'policy_version': binding['policy']['version'],
        'policy_alias': binding['policy']['alias'], 'policy_checkpoint': binding['policy']['checkpoint'],
        'base_checkpoint_sha256': c.MODEL_SHA256, 'single_update_only': True,
        'combined_token_ceiling': 32768, 'adapter_lora_id': 1}
    c.require(actor_manifest.get('actor_manifest_kind') == 'resum_native_current_head_updated_actor_v2'
        and actor_manifest['id'] == artifact.name and actor_manifest['unit'] == actor['unit']
        and actor_manifest['resource_request']['timeout_seconds'] == 12000
        and all(config.get(key) == value for key, value in expected.items())
        and actor_manifest['source_sha256'].get(str(FINISH_SOURCE.relative_to(ROOT))) == c.sha(FINISH_SOURCE),
        'Exact fresh updated head actor, immutable policy and lifecycle source required')
    last = next(worker for worker in actor['workers'] if worker['pp_rank'] == 2)
    head_path = artifact / 'imports' / ('current-head-%d.json' % last['pid'])
    installed = c.load(head_path)
    c.require(installed['pid'] == last['pid'] and installed['invocation_id'] == actor['original_service_owner']['invocation_id']
        and installed['manifest_sha256'] == c.sha(artifact / 'manifest.json')
        and installed['source_sha256'] == actor_manifest['source_sha256']
        and installed['density_basis'] == adapter.BASIS and installed['policy_unchanged_single_update_required'] is True
        and installed['trace_replay_enabled'] is False, 'Actual updated independent head install required')
    pins[str(head_path.relative_to(ROOT))] = c.sha(head_path)
    for worker in actor['workers']:
        path = artifact / 'imports' / ('scheduler-finish-%d.json' % worker['pid'])
        row = c.load(path)
        c.require(row['event'] == 'scheduler_finish_wrapper_installed' and row['pid'] == worker['pid']
            and row['invocation_id'] == actor['original_service_owner']['invocation_id']
            and row['actor_manifest_sha256'] == c.sha(artifact / 'manifest.json')
            and row['source_sha256'] == actor_manifest['source_sha256']
            and row['original_before'] == {'module': 'native_current_head_adapter_resident_v1', 'name': 'before_request'}
            and row['original_after'] == {'module': 'native_current_head_adapter_resident_v1', 'name': 'after_request_finished'}
            and row['admitted_request_finish_unchanged'] is True and row['never_admitted_finish_density_qualified'] is False,
            'Every actual updated PP needs its selected-adapter finish and scheduler-only cancel witness')
        pins[str(path.relative_to(ROOT))] = c.sha(path)
    pins.update(_updated_cpu_gate(manifest)['source_sha256'])
    return pins


def source_pins():
    pins = _updated_collector_source_v1.source_pins()
    pending = [Path(__file__), ENTRY, LAB / 'tests/test_fresh_grounded_K6_updated_collector_v1.py']
    directories = (LAB / 'adapters', LAB / 'orchestration', LAB / 'tests', ROOT / 'benchmarks')
    seen = set()
    while pending:
        path = pending.pop().resolve()
        if path in seen:
            continue
        seen.add(path)
        pins[str(path.relative_to(ROOT))] = c.sha(path)
        for node in ast.walk(ast.parse(path.read_text())):
            names = [alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module] if isinstance(node, ast.ImportFrom) and node.module else []
            for name in names:
                for directory in directories:
                    candidate = directory / (name.split('.')[0] + '.py')
                    if candidate.is_file():
                        pending.append(candidate)
                        break
    for packet, digest in ((UPDATED_ACTOR_PACKET, UPDATED_ACTOR_PACKET_SHA),
        (FROZEN_COMPACTOR_PACKET, FROZEN_COMPACTOR_PACKET_SHA)):
        c.require(c.sha(packet) == digest, 'Exact sealed updated actor and frozen compactor packets required')
        for relative, source_sha in c.load(packet)['source_sha256'].items():
            c.require(relative not in pins or pins[relative] == source_sha, 'Shared actor source differs')
            pins[relative] = source_sha
        pins[str(packet.relative_to(ROOT))] = digest
    return dict(sorted(pins.items()))


_cli = ast.parse(inspect.getsource(_updated_collector_source_v1.main))
_defaults = {'--id': 'FRESHHEADK6REQ8UPDATE2', '--task': 'requests_7505', '--seed-base': 2026100430,
    '--iteration': 2, '--episode-seconds': 3000}
_changes = 0
for node in ast.walk(_cli):
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == 'add_argument':
        if node.args and isinstance(node.args[0], ast.Constant) and node.args[0].value in _defaults:
            for keyword in node.keywords:
                if keyword.arg == 'default':
                    keyword.value = ast.Constant(_defaults[node.args[0].value]); _changes += 1
                elif keyword.arg == 'choices' and node.args[0].value == '--episode-seconds':
                    keyword.value = ast.Tuple(elts=[ast.Constant(3000)], ctx=ast.Load())
if _changes != len(_defaults):
    raise ValueError('Pinned generic collector CLI changed')
exec(compile(ast.fix_missing_locations(_cli), __file__, 'exec'), globals())


if __name__ == '__main__':
    if sys.argv[1:] == ['--cpu-updated-ready']:
        print(json.dumps(cpu_updated_ready(json.load(sys.stdin))), flush=True)
    else:
        main()
