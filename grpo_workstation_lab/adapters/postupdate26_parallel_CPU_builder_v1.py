"""Additive port/hardware bindings for two disjoint engineering26 serving pilots."""
import ast
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB, ADAPTERS, REPORTS = ROOT / 'grpo_workstation_lab', ROOT / 'grpo_workstation_lab/adapters', ROOT / 'grpo_workstation_lab/reports'


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def binding(path): return {'path': str(path), 'sha256': sha(path)}
def create(path, text):
    if path.exists():
        if path.read_text() != text: raise RuntimeError('Frozen additive source differs: ' + str(path))
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('x') as stream: stream.write(text)
    return path
def report(name, data): return binding(create(REPORTS / name, json.dumps(data, indent=2, sort_keys=True) + '\n'))


def main():
    sys.path.insert(0, str(ADAPTERS))
    original = load(REPORTS / 'postupdate26_actor_sync_paired_validation_CPU_candidate_v1.json')
    runtime_path = REPORTS / 'genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json'
    runtime = load(runtime_path)['runtime_contract']
    for relative, expected in original['source_sha256'].items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Immutable source changed: ' + relative)
    actor_source = (ADAPTERS / 'postupdate26_actor_launcher_v1.py').read_text()
    primary_text = actor_source.replace("    return frozen.argv() +", "    args = frozen.argv()\n    args[args.index('--port') + 1] = '8026'\n    return args +")
    primary = create(ADAPTERS / 'postupdate26_actor_launcher_v2.py', primary_text)
    sync_source = (ADAPTERS / 'postupdate26_sync_probe_v1.py').read_text()
    primary_sync_text = sync_source.replace('import postupdate26_actor_launcher_v1 as actor', 'import postupdate26_actor_launcher_v2 as actor').replace('127.0.0.1:8023/v1', '127.0.0.1:8026/v1')
    primary_sync = create(ADAPTERS / 'postupdate26_sync_probe_v2.py', primary_sync_text)
    secondary_tmp = create(ADAPTERS / 'postupdate26_4090_tmp_v1.py', (ADAPTERS / 'postupdate26_tmp_v1.py').read_text().replace('POSTUPDATEACTOR26V1', 'POSTUPDATEACTOR26_4090V1').replace('postupdateactor26v1', 'postupdateactor26_4090v1').replace('grpo-postup26-', 'grpo-postup26b-'))
    secondary_site = create(ADAPTERS / 'postupdate26_4090_activation_site_v1/sitecustomize.py', (ADAPTERS / 'postupdate26_activation_site_v1/sitecustomize.py').read_text().replace('POSTUPDATEACTOR26V1', 'POSTUPDATEACTOR26_4090V1'))
    secondary_text = primary_text.replace('from postupdate26_tmp_v1 import', 'from postupdate26_4090_tmp_v1 import').replace('POSTUPDATEACTOR26V1', 'POSTUPDATEACTOR26_4090V1').replace('postupdateactor26v1', 'postupdateactor26_4090v1').replace("SITE = ADAPTERS / 'postupdate26_activation_site_v1'", "SITE = ADAPTERS / 'postupdate26_4090_activation_site_v1'").replace("= '8026'", "= '8027'")
    secondary_text = secondary_text.replace("    env['TMPDIR'] =", "    env['CUDA_VISIBLE_DEVICES'] = '2,3,4'\n    env['TMPDIR'] =")
    node = next(node for node in ast.parse(secondary_text).body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'PINNED_SHA256' for target in node.targets))
    lines = secondary_text.splitlines(keepends=True)
    lines.insert(node.end_lineno - 1, ''.join('    ' + repr(str(path.relative_to(ROOT))) + ': ' + repr(sha(path)) + ',\n' for path in (secondary_tmp, secondary_site)))
    secondary_text = ''.join(lines)
    secondary = create(ADAPTERS / 'postupdate26_4090_actor_launcher_v1.py', secondary_text)
    secondary_sync_text = primary_sync_text.replace('import postupdate26_actor_launcher_v2 as actor', 'import postupdate26_4090_actor_launcher_v1 as actor').replace('postupdatesyncprobe26v1', 'postupdatesyncprobe26_4090v1').replace('POSTUPDATESYNCPROBE26V1', 'POSTUPDATESYNCPROBE26_4090V1').replace('127.0.0.1:8026/v1', '127.0.0.1:8027/v1')
    secondary_sync = create(ADAPTERS / 'postupdate26_4090_sync_probe_v1.py', secondary_sync_text)
    generated = [primary, primary_sync, secondary_tmp, secondary_site, secondary, secondary_sync]
    for path in generated: ast.parse(path.read_text())
    import postupdate26_actor_launcher_v1 as original_actor
    import postupdate26_actor_launcher_v2 as actor_a
    import postupdate26_4090_actor_launcher_v1 as actor_b
    import postupdate26_sync_probe_v1 as sync_old
    import postupdate26_sync_probe_v2 as sync_a
    import postupdate26_4090_sync_probe_v1 as sync_b
    import postupdate26_controls_v1 as controls
    import torch
    checks = []
    for actor, port, indices in ((actor_a, '8026', '0,1,5'), (actor_b, '8027', '2,3,4')):
        expected = original_actor.argv(); expected[expected.index('--port') + 1] = port
        assert actor.argv() == expected
        env = actor.launch_env({}); old_env = original_actor.launch_env({})
        expected_env = {key: value.replace(str(original_actor.ARTIFACT), str(actor.ARTIFACT)).replace(str(original_actor.SITE), str(actor.SITE)).replace(str(original_actor.TMP), str(actor.TMP)) for key, value in old_env.items()}
        expected_env['CUDA_VISIBLE_DEVICES'] = indices
        assert env == expected_env
        assert actor.controls is controls and actor.require_restored_export.__code__.co_code == original_actor.require_restored_export.__code__.co_code
        assert actor.require_restored_export.__code__.co_consts == original_actor.require_restored_export.__code__.co_consts
        actor.verify_sources()
    assert actor_a.UNIT != actor_b.UNIT and actor_a.ARTIFACT != actor_b.ARTIFACT and actor_a.TMP != actor_b.TMP and actor_a.SITE != actor_b.SITE
    assert len(os.fsencode(str(actor_b.TMP))) + 1 + 64 <= 107
    checks.append({'check': 'exact_port_and_GPU_namespace_delta_only_same_serving_argv_environment_and_six_restore_gate', 'status': 'pass'})
    for probe in (sync_a, sync_b):
        for name in ('service_gate', 'join'):
            assert getattr(probe, name).__code__.co_code == getattr(sync_old, name).__code__.co_code
            assert getattr(probe, name).__code__.co_consts == getattr(sync_old, name).__code__.co_consts
    expected_tree = ast.dump(ast.parse(primary_sync_text.replace('postupdate26_actor_launcher_v2', 'postupdate26_actor_launcher_v1').replace('8026', '8023')), include_attributes=False)
    assert expected_tree == ast.dump(ast.parse(sync_source), include_attributes=False)
    assert secondary_tmp.read_text().replace('POSTUPDATEACTOR26_4090V1','POSTUPDATEACTOR26V1').replace('postupdateactor26_4090v1','postupdateactor26v1').replace('grpo-postup26b-','grpo-postup26-') == (ADAPTERS / 'postupdate26_tmp_v1.py').read_text()
    assert secondary_site.read_text().replace('POSTUPDATEACTOR26_4090V1','POSTUPDATEACTOR26V1') == (ADAPTERS / 'postupdate26_activation_site_v1/sitecustomize.py').read_text()
    checks.append({'check': 'unchanged_all3PP_active_GPU_A_scaledB_raw_request_join_and_private_tmp_activation_bodies', 'status': 'pass'})
    assert not torch.cuda.is_initialized()
    sources = dict(original['source_sha256'])
    for path in generated + [Path(__file__), REPORTS / 'postupdate26_actor_sync_paired_validation_CPU_candidate_v1.json', REPORTS / 'postupdate26_conditional_CPU_handoff_v1.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    checked = report('postupdate26_parallel_namespace_focused_CPU_checks_v1.json', {'kind':'postupdate26_parallel_namespace_focused_CPU_checks_v1', 'status':'pass', 'checks': checks, 'CUDA_initialized':False, 'GPU_HTTP_Docker_systemd_or_lease_actions':False, 'reused_CPU7': original['CPU_checks'], 'checked_additive_source_sha256':{str(path.relative_to(ROOT)):sha(path) for path in generated}, 'no_new_math_or_transport_review_required':True})
    sources[str(Path(checked['path']).relative_to(ROOT))] = checked['sha256']
    entries = []
    for actor, probe, label, port, indices, task in ((actor_a, primary_sync, '5090',8026,[0,1,5],1),(actor_b,secondary_sync,'4090',8027,[2,3,4],78)):
        candidate = json.loads(json.dumps(original))
        candidate.update(kind='postupdate26_parallel_' + label + '_CPU_candidate_v1', source_sha256=sources, source_count=len(sources), status='CPU7_reused_and_namespace_CPU2_pass_engineering_pilot_no_admission', namespace_focused_CPU_checks=checked)
        a = candidate['actor']; a.update(id=actor.EXPERIMENT_ID, entry=str(Path(actor.__file__)), unit=actor.UNIT, argv=actor.argv(), environment=actor.launch_env({}), resources={**a['resources'],'physical_gpu_indices':indices,'ram_gib':80,'cpu_threads':8})
        a['root_command'][-2] = str(Path(actor.__file__))
        a['expected_learner_norm_arithmetic'] = runtime['weighted_norm_arithmetic']
        a['expected_learner_unweighted_V_norm_arithmetic'] = runtime['unweighted_v_norm_arithmetic']
        a['expected_learner_actor_arithmetic_candidate'] = runtime['actor_arithmetic_candidate']
        for key in tuple(a):
            if 'literal' in key: a.pop(key)
        for k,v in tuple(candidate['sync_probe'].items()):
            if isinstance(v,str): candidate['sync_probe'][k] = v.replace('postupdate26_sync_probe_v1.py',Path(probe).name).replace('POSTUPDATESYNCPROBE26V1','POSTUPDATESYNCPROBE26_4090V1' if label=='4090' else 'POSTUPDATESYNCPROBE26V1').replace('postupdatesyncprobe26v1','postupdatesyncprobe26_4090v1' if label=='4090' else 'postupdatesyncprobe26v1').replace('8023',str(port)).replace('POSTUPDATEACTOR26V1',actor.EXPERIMENT_ID)
        commands = []
        for command in candidate['validation']['commands']:
            if command['task_number'] != task: continue
            command['argv'] = [value.replace('127.0.0.1:8023', '127.0.0.1:'+str(port)).replace('POSTUPDATEACTOR26V1', actor.EXPERIMENT_ID).replace('POSTUPDATEPAIREDVALIDATION26V1','POSTUPDATEPAIREDVALIDATION26_'+label+'V1') for value in command['argv']]
            command['required_environment']['GRPO_LAB_K6_EXPECTED_BASE_URL'] = 'http://127.0.0.1:'+str(port)+'/v1'
            commands.append(command)
        candidate['validation']['commands'] = commands
        candidate['validation']['pair_hardware_scope'] = label + '; base and updated share this exact actor/seed/config'
        candidate['execution_gates'][-1] = 'This actor actual neutral sync probe all3PP active ID/token mapping/q-v A/scaledB bytes before its two same-hardware paired episodes'
        candidate_binding = report('postupdate26_parallel_' + label + '_CPU_candidate_v1.json', candidate)
        template = load(REPORTS / 'postupdate26_root_binding_template_v1.json')
        template.update(kind='postupdate26_parallel_' + label + '_root_binding_template_v1', source_sha256={**sources,str(Path(candidate_binding['path']).relative_to(ROOT)):candidate_binding['sha256']}, actor_command_argv=a['root_command'], paired_validation_commands=commands, required_actual_receipts_before_template_authorization=candidate['execution_gates'], CPU_candidate=candidate_binding, namespace_focused_CPU_checks=checked, pair_hardware_scope=candidate['validation']['pair_hardware_scope'])
        template['sync_probe_manifest_path'] = str(LAB / 'experiments' / ('POSTUPDATESYNCPROBE26_4090V1' if label=='4090' else 'POSTUPDATESYNCPROBE26V1') / 'manifest.json')
        manifest = template['sync_probe_manifest_template']; manifest['base_url'] = 'http://127.0.0.1:'+str(port)+'/v1'; manifest['source_sha256'] = template['source_sha256']
        # Actual process, invocation, adapter, and registry fields remain root-bound placeholders.
        template_binding = report('postupdate26_parallel_' + label + '_root_binding_template_v1.json',template)
        entries.append({'hardware':label,'task_number':task,'CPU_candidate':candidate_binding,'root_binding_template':template_binding,'actor':a,'sync_probe':candidate['sync_probe']})
    final = {'kind':'postupdate26_parallel_conditional_CPU_handoff_v1','status':'CPU7_reused_and_namespace_CPU2_pass_conditional_no_actions','mode':'engineering_diagnostic_only','canonical_matched_policy_qualified':False,'learner_serving_density_equivalence_qualified':False,'serving_scope':'crossbackend engineering pilot; task1 pair on5090 and task78 pair on4090','namespace_CPU_checks':checked,'runtime_contract':binding(runtime_path),'prior_primary_CPU_handoff':binding(REPORTS / 'postupdate26_conditional_CPU_handoff_v1.json'),'actors':entries,'resource_plan':{'actor_ram_gib_each':80,'episode_ram_gib_each':12,'aggregate_ram_gib':184,'aggregate_cpu_threads':24,'actor_cpu_threads_each':8,'episode_cpu_threads_each':4,'docker_slots_each_episode':1,'max_concurrent_episodes':2,'gpu_sets_disjoint':True,'ports':[8026,8027]},'runtime_admission':False,'optimizer_admission':False,'GPU_HTTP_Docker_systemd_or_lease_actions':False,'actual_serving_hardware_qualification':False,'source_count':len(sources)}
    print(json.dumps(report('postupdate26_parallel_conditional_CPU_handoff_v1.json',final)))


if __name__ == '__main__': main()
