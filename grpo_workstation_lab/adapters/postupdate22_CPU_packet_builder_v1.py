"""CPU-only, additive postupdate22 bindings from sealed reviewed postupdate18."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
REPORTS = LAB / 'reports'
ADAPTERS = LAB / 'adapters'
NATIVE_KEYS = ('native_base_projection_forward', 'native_base_projection_input_gradient',
    'native_base_projection_count', 'native_QKV_group_count', 'native_gate_up_group_count',
    'native_marlin_use_fp32_reduce', 'native_marlin_use_atomic_add', 'native_gpu_cache_scope',
    'native_cpu_cache_scope', 'native_cpu_cache_limit_bytes')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def binding(path):
    return {'path': str(path), 'sha256': sha(path)}


def write_new(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise RuntimeError('Existing new namespace differs: ' + str(path))
    else:
        with path.open('x') as stream:
            stream.write(text)


def publish(name, value):
    path = REPORTS / name
    write_new(path, json.dumps(value, indent=2, sort_keys=True) + '\n')
    return binding(path)


def namespace(value):
    for old, new in (('postupdate18', 'postupdate22'), ('POSTUPDATEACTOR18', 'POSTUPDATEACTOR22'),
            ('POSTUPDATESYNCPROBE18', 'POSTUPDATESYNCPROBE22'),
            ('POSTUPDATEPAIREDVALIDATION18', 'POSTUPDATEPAIREDVALIDATION22'),
            ('postupdateactor18', 'postupdateactor22'), ('postupdatesyncprobe18', 'postupdatesyncprobe22'),
            ('K6MATCHEDCASTUPDATE18', 'K6MATCHEDCASTUPDATE22'), ('K6RESTOREONLY18', 'K6RESTOREONLY22'),
            ('qat_recomputed_serial_update_v18', 'qat_recomputed_serial_update_v22'),
            ('k6_restore_only_v18', 'k6_restore_only_v22'),
            ('qat_bf16_recomputed_policy_v18', 'qat_bf16_recomputed_policy_v22'),
            ('k6_matched_cast18', 'k6_matched_cast22'), ('update18', 'update22'),
            ('updated18', 'updated22'), ('restore18', 'restore22'), ('factory18', 'factory22'),
            ('postup18', 'postup22')):
        value = value.replace(old, new)
    return value


def rebind(value):
    if isinstance(value, str): return namespace(value)
    if isinstance(value, list): return [rebind(item) for item in value]
    if isinstance(value, dict): return {namespace(key): rebind(item) for key, item in value.items()}
    return value


def main():
    runtime_path = REPORTS / 'k6_matched_cast22_actual_runtime_contract_CPU_v1.json'
    handoff_path = REPORTS / 'k6_matched_cast22_conditional_CPU_handoff_v1.json'
    update_path = REPORTS / 'qat_recomputed_serial_update_v22_CPU_candidate.json'
    restore_path = REPORTS / 'k6_restore_only_v22_CPU_candidate.json'
    runtime = json.loads(runtime_path.read_text())
    sys.path.insert(0, str(ADAPTERS))
    import qat_recomputed_serial_update_v22 as update22
    if runtime['kind'] != 'qat_recomputed_serial_update_v22' or any(
            runtime[key] != update22.CONTRACT[key] for key in NATIVE_KEYS):
        raise RuntimeError('Actual update22 native runtime Contract binding differs')
    old = json.loads((REPORTS / 'postupdate18_actor_sync_paired_validation_CPU_candidate_v1.json').read_text())
    for relative, expected in old['source_sha256'].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError('Sealed postupdate18 source changed: ' + relative)
    generated = []
    suffixes = ('controls_v1.py', 'tmp_v1.py', 'resident_hook_v1.py', 'sync_probe_v1.py',
        'capture_runner_v1.py', 'activation_site_v1/sitecustomize.py', 'CPU_checks_v1.py')
    for suffix in suffixes:
        source = ADAPTERS / ('postupdate18_' + suffix)
        target = ADAPTERS / ('postupdate22_' + suffix)
        text = namespace(source.read_text())
        if suffix == 'controls_v1.py':
            text = text.replace("RUNTIME_CONTRACT_SHA = '40ca74e51dd444eb2f74a758eb23646415487232e1264758868424c7b4dfff78'",
                'RUNTIME_CONTRACT_SHA = ' + repr(sha(runtime_path)))
            text = text.replace("'unweighted_v_norm_arithmetic', 'unweighted_v_norm_count')):",
                "'unweighted_v_norm_arithmetic', 'unweighted_v_norm_count',\n            "
                + ', '.join(repr(key) for key in NATIVE_KEYS) + ')):' )
            text = text.replace("'runtime_loaded_adapter_verified': False}",
                "'runtime_loaded_adapter_verified': False,\n        'native_projection_runtime': {key: runtime[key] for key in "
                + repr(NATIVE_KEYS) + '}}')
        if suffix == 'CPU_checks_v1.py':
            needle = "    results.append({'check': 'exact_frozen17_norm_runtime_and_genuine_input_bindings', 'status': 'pass'})"
            replacement = "    for key, value in " + repr({key: runtime[key] for key in NATIVE_KEYS}) + ".items():\n        assert runtime[key] == value\n        must_reject(lambda key=key: controls.require_runtime_contract({**runtime, key: 'wrong-native-contract'}, runtime))\n"
            text = text.replace(needle, replacement + "    results.append({'check': 'exact_frozen19_native_norm_runtime_and_genuine_input_bindings', 'status': 'pass'})")
        ast.parse(text)
        write_new(target, text)
        generated.append(target)
    actor_source = ADAPTERS / 'postupdate18_actor_launcher_v1.py'
    actor_path = ADAPTERS / 'postupdate22_actor_launcher_v1.py'
    actor_text = namespace(actor_source.read_text())
    tree = ast.parse(actor_text)
    pin_node = next(node for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == 'PINNED_SHA256' for target in node.targets))
    pins = ast.literal_eval(ast.Dict(keys=pin_node.value.keys[1:], values=pin_node.value.values[1:]))
    for relative in tuple(pins): pins[relative] = sha(ROOT / relative)
    for path in (ADAPTERS / 'qat_actor_native_marlin_linear_v1.py',
            ADAPTERS / 'qat_actor_native_marlin_linear_v4.py',
            REPORTS / 'qat_actor_native_marlin_linear_v4_CPU_candidate.json',
            REPORTS / 'qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json'):
        pins[str(path.relative_to(ROOT))] = sha(path)
    lines = actor_text.splitlines(keepends=True)
    lines[pin_node.lineno - 1:pin_node.end_lineno] = [
        'PINNED_SHA256 = {**frozen.PINNED_SHA256,\n'
        + ''.join('    ' + repr(key) + ': ' + repr(value) + ',\n' for key, value in pins.items()) + '}\n']
    write_new(actor_path, ''.join(lines)); generated.append(actor_path)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(ADAPTERS),
        'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}
    checked_sources = {str(path.relative_to(ROOT)): sha(path) for path in generated + [runtime_path]}
    checks_path = REPORTS / 'postupdate22_focused_CPU_checks_v1.json'
    if checks_path.exists():
        checks = json.loads(checks_path.read_text())
        if checks.get('checked_new_namespace_source_sha256') != checked_sources:
            raise RuntimeError('Cached focused CPU check source binding differs')
    else:
        checked = subprocess.run([sys.executable, str(ADAPTERS / 'postupdate22_CPU_checks_v1.py')],
            env=env, text=True, capture_output=True)
        if checked.returncode: raise RuntimeError(checked.stdout + checked.stderr)
        checks = json.loads(checked.stdout)
        checks['checked_new_namespace_source_sha256'] = checked_sources
    if checks['status'] != 'pass' or len(checks['checks']) != 7 or checks['CUDA_initialized']:
        raise RuntimeError('Focused CPU7 proof groups differ')
    checks_binding = publish('postupdate22_focused_CPU_checks_v1.json', checks)
    if '--prepare-only' in sys.argv:
        print(json.dumps({'focused_CPU_checks': checks_binding, 'new_sources': checked_sources,
            'source_packet_sealing_pending': True, 'runtime_admission': False}))
        return
    update = json.loads(update_path.read_text())
    restore = json.loads(restore_path.read_text())
    json.loads(handoff_path.read_text())
    created = datetime.now(timezone.utc).isoformat()
    reuse = rebind(json.loads((REPORTS / 'postupdate18_focused_CPU_namespace_source_reuse_v1.json').read_text()))
    reuse.update(created_at_utc=created, focused_CPU_checks=checks_binding,
        status='namespace_equivalence_and_frozen19_native_runtime_binding_CPU7_pass',
        prior18_handoff=binding(REPORTS / 'postupdate18_conditional_CPU_handoff_v1.json'),
        controlled_changes=['controls19 exact native410/QKV60/gateup60 runtime plus unchanged361weighted/60V metadata',
            'actor19 exact update22/restore22/factory22/helper/runtime pins; all6 actual restore gate unchanged',
            'same seven focused proof groups; native runtime fields each have a tamper rejection'])
    reuse.pop('prior17_handoff', None)
    unchanged_suffixes = ('resident_hook_v1.py', 'sync_probe_v1.py', 'capture_runner_v1.py',
        'tmp_v1.py', 'activation_site_v1/sitecustomize.py')
    reuse['namespace_only_sources'] = []
    for suffix in unchanged_suffixes:
        before = ADAPTERS / ('postupdate18_' + suffix); after = ADAPTERS / ('postupdate22_' + suffix)
        if namespace(before.read_text()) != after.read_text(): raise RuntimeError('Unchanged reviewed body differs')
        reuse['namespace_only_sources'].append({'frozen18_source': binding(before),
            'new19_source': binding(after), 'namespace_replacement_only': True})
    reuse_binding = publish('postupdate22_focused_CPU_namespace_source_reuse_v1.json', reuse)
    sources = dict(old['source_sha256'])
    for packet in (update, restore):
        for relative, expected in packet['source_sha256'].items():
            if relative in sources and sources[relative] != expected:
                raise RuntimeError('Shared immutable source pin conflicts: ' + relative)
            sources[relative] = expected
    for path in generated + [Path(__file__), runtime_path, handoff_path, update_path, restore_path,
            Path(checks_binding['path']), Path(reuse_binding['path']),
            REPORTS / 'postupdate18_conditional_CPU_handoff_v1.json',
            REPORTS / 'qat_actor_native_marlin_linear_v1_independent_CPU_source_review_v1.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for relative, expected in sources.items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Final source pin changed: ' + relative)
    candidate = rebind(old)
    candidate.update(created_at_utc=created, source_sha256=sources, source_count=len(sources),
        status='CPU7_pass_reviewed_unchanged_logic_reused_conditional_actual_native_FW_VJP_32k_update_restore_root_admission',
        current_upstream_update_candidate_status=update['status'],
        CPU_checks=checks_binding, focused_namespace_source_reuse=reuse_binding,
        conditional_update22_handoff=binding(handoff_path),
        expected_update22_runtime_contract=binding(runtime_path),
        prior_conditional18_serving_preparation=binding(REPORTS / 'postupdate18_conditional_CPU_handoff_v1.json'))
    candidate.pop('prior_conditional17_serving_preparation', None)
    candidate['actor']['expected_learner_native_projection_runtime'] = {key: runtime[key] for key in NATIVE_KEYS}
    candidate['execution_gates'][0] = 'Actual factory22 native410 source-backed genuine actor numerical qualification and actual GPU fixed-input VJP'
    candidate['execution_gates'][1] = 'Actual factory22 native changed-forward whole-model32768 backward on all6 with finite adapter gradients'
    candidate_binding = publish('postupdate22_actor_sync_paired_validation_CPU_candidate_v1.json', candidate)
    closure = rebind(json.loads((REPORTS / 'postupdate18_root_launch_closure_v1.json').read_text()))
    closure.update(created_at_utc=created, CPU_packet=candidate_binding,
        conditional_update22_handoff=binding(handoff_path), namespace_source_reuse=reuse_binding,
        source_sha256={**sources, str(Path(candidate_binding['path']).relative_to(ROOT)): candidate_binding['sha256']})
    closure['source_count'] = len(closure['source_sha256'])
    closure['root_runtime_instructions'] = 'Use sealed commands only after actual factory22 native numerical and GPU VJP qualification, all6 whole-model32768 backward, genuine update22+export and all6 zero-step restore22. Root alone freezes live owner/resources/socket/lease and actual adapter bytes. Neutral sync precedes four frozen paired validation episodes; internal test remains closed.'
    closure_binding = publish('postupdate22_root_launch_closure_v1.json', closure)
    template = rebind(json.loads((REPORTS / 'postupdate18_root_binding_template_v1.json').read_text()))
    template.update(created_at_utc=created, root_launch_closure=closure_binding,
        source_sha256={**closure['source_sha256'], str(Path(closure_binding['path']).relative_to(ROOT)): closure_binding['sha256']})
    template['required_actual_receipts_before_template_authorization'] = candidate['execution_gates']
    template['sync_probe_manifest_template']['source_sha256'] = template['source_sha256']
    for path in generated: ast.parse(path.read_text())
    if len(template['paired_validation_commands']) != 4:
        raise RuntimeError('Exactly four frozen paired commands required')
    for item in template['paired_validation_commands']:
        argv = item['argv']
        if argv[1] != str(ADAPTERS / 'postupdate22_capture_runner_v1.py') or any(
                argv[argv.index(flag) + 1] != value for flag, value in (
                    ('--context', '32768'), ('--max-output-tokens', '2048'), ('--max-steps', '24'))):
            raise RuntimeError('Frozen validation namespace/token/step budget differs')
        if 'POSTUPDATEPAIREDVALIDATION22V1/' not in argv[argv.index('--output-dir') + 1]:
            raise RuntimeError('Fresh22 validation output namespace differs')
    for relative, expected in template['source_sha256'].items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Final template closure source differs')
    template_binding = publish('postupdate22_root_binding_template_v1.json', template)
    final = rebind(json.loads((REPORTS / 'postupdate18_conditional_CPU_handoff_v1.json').read_text()))
    final.update(created_at_utc=created, CPU_candidate=candidate_binding, CPU_checks=checks_binding,
        current_upstream_update_candidate_status=update['status'],
        namespace_source_reuse=reuse_binding, root_binding_template=template_binding,
        root_launch_closure=closure_binding, runtime_contract=binding(runtime_path),
        update22_handoff=binding(handoff_path), source_count=len(template['source_sha256']),
        status='conditional_CPU7_pass_factory22_native_runtime_source_closure_no_execution_admission',
        native_projection_runtime={key: runtime[key] for key in NATIVE_KEYS},
        postupdate18_serving_preparation_mutated=False,
        pending_actual_gates=candidate['execution_gates'])
    final.pop('factory22_semantics', None); final.pop('postupdate17_serving_preparation_mutated', None)
    final['factory22_semantics'] = {key: runtime[key] for key in (
        'weighted_norm_arithmetic', 'weighted_norm_count', 'unweighted_v_norm_arithmetic', 'unweighted_v_norm_count')}
    result = publish('postupdate22_conditional_CPU_handoff_v1.json', final)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
