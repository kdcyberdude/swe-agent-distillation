"""CPU-only engineering26 serving/sync/paired pilot; canonical qualification remains false."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
ADAPTERS, REPORTS = LAB / 'adapters', LAB / 'reports'
ENGINEERING_KEYS = ('native_cpu_cache_scope','native_cpu_cache_limit_bytes','eager_norm_forward',
    'eager_norm_count','eager_norm_token_chunk','eager_norm_input_gradient',
    'norm_GPU_cache_release_before_cat_and_VJP','mode','canonical_matched_policy_qualified')
SUFFIXES = ('controls_v1.py', 'tmp_v1.py', 'resident_hook_v1.py', 'sync_probe_v1.py',
    'capture_runner_v1.py', 'activation_site_v1/sitecustomize.py', 'CPU_checks_v1.py')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def binding(path): return {'path': str(path), 'sha256': sha(path)}
def load(path): return json.loads(Path(path).read_text())


def write_new(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text: raise RuntimeError('Existing frozen namespace differs: ' + str(path))
    else:
        with path.open('x') as stream: stream.write(text)


def publish(name, value):
    path = REPORTS / name; write_new(path, json.dumps(value, indent=2, sort_keys=True) + '\n')
    return binding(path)


def namespace(value):
    for old,new in (
        ('qat_recomputed_serial_update_v23','qatrecomputed_engineering_update_v26'),
        ('k6_restore_only_v23','k6_engineering_restore_only_v26'),
        ('qat_bf16_recomputed_policy_v23','qat_bf16_recomputed_policy_v25'),
        ('K6MATCHEDCASTUPDATE23','K6ENGINEERINGUPDATE26'),
        ('K6RESTOREONLY23','K6ENGINEERINGRESTOREONLY26'),
        ('k6_matched_cast23_actual_runtime_contract_CPU_v1.json','genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json'),
        ('postupdate23','postupdate26'),('POSTUPDATEACTOR23','POSTUPDATEACTOR26'),
        ('POSTUPDATESYNCPROBE23','POSTUPDATESYNCPROBE26'),('POSTUPDATEPAIREDVALIDATION23','POSTUPDATEPAIREDVALIDATION26'),
        ('postupdateactor23','postupdateactor26'),('postupdatesyncprobe23','postupdatesyncprobe26'),
        ('updated23','updated26'),('update23','update26'),('restore23','restore26'),('factory23','factory25'),
        ('postup23','postup26'),('resum-k6-p1','engineering26-p1'),
        ('gemma4-k6-matchedcast-p1','gemma4-k6-engineering26-p1')):
        value=value.replace(old,new)
    return value


def rebind(value):
    if isinstance(value, str): return namespace(value)
    if isinstance(value, list): return [rebind(item) for item in value]
    if isinstance(value, dict): return {namespace(key): rebind(item) for key, item in value.items()}
    return value


def main():
    runtime_path = REPORTS / 'genuine_K6_engineering26_actual_runtime_contract_CPU_v1.json'
    runtime = load(runtime_path)['runtime_contract']; sys.path.insert(0, str(ADAPTERS))
    import qatrecomputed_engineering_update_v26 as update26
    if runtime['kind'] != update26.CONTRACT['kind'] or any(runtime[key] != update26.CONTRACT[key] for key in ENGINEERING_KEYS):
        raise RuntimeError('Actual engineering26 eager/cache Contract differs')
    old = load(REPORTS / 'postupdate23_actor_sync_paired_validation_CPU_candidate_v1.json')
    for relative, expected in old['source_sha256'].items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Frozen23 source changed: ' + relative)
    generated = []
    for suffix in SUFFIXES:
        source = ADAPTERS / ('postupdate23_' + suffix); target = ADAPTERS / ('postupdate26_' + suffix)
        text = namespace(source.read_text())
        if suffix == 'controls_v1.py':
            text = text.replace("RUNTIME_CONTRACT_SHA = 'e73cb442da4ef2e09196baa82b2848490e7d597f9705c18d3ff60df1fb2c5923'",
                'RUNTIME_CONTRACT_SHA = ' + repr(sha(runtime_path)))
            text = text.replace("'literal_norm_", "'eager_norm_")
            text = text.replace("'eager_norm_input_gradient'", "'eager_norm_input_gradient', 'norm_GPU_cache_release_before_cat_and_VJP', 'mode', 'canonical_matched_policy_qualified'")
            text = text.replace("'qatrecomputed_engineering_update_v26'", "'genuine_K6_engineering_update_v26'")
            text = text.replace('expected = json.loads(RUNTIME_CONTRACT.read_text())',
                "expected = json.loads(RUNTIME_CONTRACT.read_text())['runtime_contract']")
            text = text.replace('QATSERVICEV93_emulate_precision_casts_true', runtime['actor_arithmetic_candidate'])
            text = text.replace('genuine matched-cast update26 provenance differs','genuine engineering update26 provenance differs')
            text = text.replace("    expected = json.loads(RUNTIME_CONTRACT.read_text())['runtime_contract']", "    expected = json.loads(RUNTIME_CONTRACT.read_text())['runtime_contract']\n    if expected.get('mode') != 'engineering_diagnostic_only' or expected.get('canonical_matched_policy_qualified') is not False or contract.get('canonical_matched_policy_qualified') is not False:\n        raise ValueError('Only explicit engineering diagnostic scope is accepted')")
        if suffix == 'CPU_checks_v1.py':
            text = text.replace('runtime = json.loads(controls.RUNTIME_CONTRACT.read_text())',
                "runtime = json.loads(controls.RUNTIME_CONTRACT.read_text())['runtime_contract']")
            tree=ast.parse(text); replacements=[]
            for node in ast.walk(tree):
                if isinstance(node,ast.Dict) and any(isinstance(key,ast.Constant) and key.value=='literal_norm_forward' for key in node.keys):
                    replacements.append((node.lineno,node.end_lineno,node.col_offset,node.end_col_offset))
            if len(replacements)!=1:raise RuntimeError('Frozen23 literal runtime CPU anchor differs')
            begin,end,column,end_column=replacements[0];lines=text.splitlines(keepends=True)
            lines[begin-1:end]=[lines[begin-1][:column]+repr({key:runtime[key] for key in ENGINEERING_KEYS})+lines[end-1][end_column:]]
            text=''.join(lines).replace('exact_frozen23_literal_native_norm_runtime_and_genuine_input_bindings','exact_engineering26_eager_native_runtime_and_genuine_input_bindings')
        ast.parse(text); write_new(target, text); generated.append(target)
    actor_path = ADAPTERS / 'postupdate26_actor_launcher_v1.py'
    actor_text = namespace((ADAPTERS / 'postupdate23_actor_launcher_v1.py').read_text()); tree = ast.parse(actor_text)
    node = next(node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == 'PINNED_SHA256' for target in node.targets))
    pins = ast.literal_eval(ast.Dict(keys=node.value.keys[1:], values=node.value.values[1:]))
    for relative in tuple(pins): pins[relative] = sha(ROOT / relative)
    for path in (ADAPTERS / 'qat_actor_native_marlin_linear_v4.py',
            ADAPTERS / 'qat_actor_eager_native_norm_forward_v2.py',
            ADAPTERS / 'actor93_actual_norm_audit_capture_v1.py',
            ADAPTERS / 'actor93_norm_audit_literal5376_kernel_v1.py',
            ADAPTERS / 'actor93_qkv_norm_endpoint_reference_v1.py',
            ADAPTERS / 'actor93_qkv_norm_endpoint_kernels_v1.py',
            REPORTS / 'qat_actor_eager_native_norm_forward_v2_CPU_candidate.json',
            REPORTS / 'qat_actor_eager_native_norm_forward_v1_independent_CPU_source_review24_v1.json'):
        pins[str(path.relative_to(ROOT))] = sha(path)
    lines = actor_text.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = ['PINNED_SHA256 = {**frozen.PINNED_SHA256,\n'
        + ''.join('    ' + repr(key) + ': ' + repr(value) + ',\n' for key, value in pins.items()) + '}\n']
    actor_text=''.join(lines).replace('Separate matched-cast actor loading the genuine published update26 adapter.', 'Separate compiled actor93 loading an engineering26 adapter; crossbackend pilot only.')
    actor_text=actor_text.replace("    return {**data, 'adapter_state':", "    return {**data, 'mode': 'engineering_diagnostic_only', 'canonical_matched_policy_qualified': False, 'serving_scope': 'crossbackend engineering pilot', 'adapter_state':")
    write_new(actor_path,actor_text);generated.append(actor_path)
    checked_sources = {str(path.relative_to(ROOT)): sha(path) for path in generated + [runtime_path]}
    checks_path = REPORTS / 'postupdate26_focused_CPU_checks_v1.json'
    if checks_path.exists():
        checks = load(checks_path)
        if checks['checked_new_namespace_source_sha256'] != checked_sources: raise RuntimeError('Cached CPU checks differ')
    else:
        checked = subprocess.run([sys.executable, str(ADAPTERS / 'postupdate26_CPU_checks_v1.py')],
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(ADAPTERS),
                'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}, capture_output=True, text=True)
        if checked.returncode: raise RuntimeError(checked.stdout + checked.stderr)
        checks = json.loads(checked.stdout); checks['checked_new_namespace_source_sha256'] = checked_sources
    if checks['status'] != 'pass' or len(checks['checks']) != 7 or checks['CUDA_initialized']: raise RuntimeError('Focused CPU7 failed')
    checked_binding = publish('postupdate26_focused_CPU_checks_v1.json', checks)
    if '--prepare-only' in sys.argv:
        print(json.dumps({'CPU_checks': checked_binding, 'source_packet_sealing_pending': True, 'runtime_admission': False})); return
    update_path = REPORTS / 'qatrecomputed_engineering_update_v26_CPU_candidate.json'
    restore_path = REPORTS / 'k6_engineering_restore_only_v26_CPU_candidate.json'
    handoff_path = REPORTS / 'genuine_K6_engineering26_conditional_CPU_handoff_v1.json'
    update, restore = load(update_path), load(restore_path); load(handoff_path)
    created = datetime.now(timezone.utc).isoformat()
    reused = []
    for suffix in ('resident_hook_v1.py', 'sync_probe_v1.py', 'capture_runner_v1.py', 'tmp_v1.py', 'activation_site_v1/sitecustomize.py'):
        source, target = (ADAPTERS / (prefix + suffix) for prefix in ('postupdate23_', 'postupdate26_'))
        if namespace(source.read_text()) != target.read_text(): raise RuntimeError('Reviewed unchanged23 body differs')
        reused.append({'frozen23_source': binding(source), 'new26_source': binding(target), 'namespace_replacement_only': True})
    reuse_binding = publish('postupdate26_focused_CPU_namespace_source_reuse_v1.json', {
        'kind': 'postupdate26_focused_CPU_namespace_source_reuse_v1', 'namespace_only_sources': reused,
        'focused_CPU_checks': checked_binding, 'prior19_handoff': binding(REPORTS / 'postupdate23_conditional_CPU_handoff_v1.json'),
        'new_independent_review_requested': False, 'engineering_metadata_fields_each_tamper_checked': list(ENGINEERING_KEYS),
        'serving_capacity_binding_present': False, 'status': 'namespace_only_five_bodies_and_CPU7_pass'})
    sources = dict(old['source_sha256'])
    for packet in (update, restore):
        for relative, expected in packet['source_sha256'].items():
            if relative in sources and sources[relative] != expected: raise RuntimeError('Immutable pin conflict: ' + relative)
            sources[relative] = expected
    for path in generated + [Path(__file__), runtime_path, update_path, restore_path, handoff_path,
            Path(checked_binding['path']), Path(reuse_binding['path']), REPORTS / 'postupdate23_conditional_CPU_handoff_v1.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for relative, expected in sources.items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Final source changed: ' + relative)
    candidate = rebind(old); candidate.update(created_at_utc=created, source_sha256=sources, source_count=len(sources),
        status='conditional_CPU7_pass_engineering26_eager_runtime_and_reviewed23_transport_no_admission',
        CPU_checks=checked_binding, focused_namespace_source_reuse=reuse_binding,
        current_upstream_update_candidate_status={'kind': update['kind'], 'CPU_tests_passed': update['CPU_tests_passed'], 'actual_GPU_update_export_resume_verified': update['actual_GPU_update_export_resume_verified'], 'canonical_matched_policy_qualified': update['canonical_matched_policy_qualified']}, conditional_engineering26_handoff=binding(handoff_path),
        expected_engineering26_runtime_contract=binding(runtime_path))
    candidate['actor']['expected_learner_engineering_runtime'] = {key: runtime[key] for key in ENGINEERING_KEYS}
    candidate['execution_gates'][0] = 'Explicit root engineering26 decision +all44754 finite original behavior/current audit and unchanged .02/.10 comparison recorded; canonical matched-policy qualification remains false'
    candidate.pop('conditional_update26_handoff', None)
    candidate['expected_update26_runtime_contract'] = binding(runtime_path)
    candidate['actor'].pop('expected_learner_literal_runtime', None)
    candidate['execution_gates'][2] = 'Actual immutable freshK6 engineering26 initial audit preserves all44754 original behavior scores and strict gates; exactly one optimizer update/export with canonical qualification false'
    candidate['execution_gates'][1] = 'Actual source-matched factory25 full32768 BW20 on all6, finite/nonzero adapters and frozen base; one engineering26 update/export and all6 exact restore before serving'
    candidate.update(mode='engineering_diagnostic_only',canonical_matched_policy_qualified=False,serving_scope='crossbackend engineering pilot',learner_serving_density_equivalence_qualified=False)
    packet_binding = publish('postupdate26_actor_sync_paired_validation_CPU_candidate_v1.json', candidate)
    closure = rebind(load(REPORTS / 'postupdate23_root_launch_closure_v1.json'))
    closure.update(created_at_utc=created, CPU_packet=packet_binding, conditional_engineering26_handoff=binding(handoff_path),
        namespace_source_reuse=reuse_binding, source_sha256={**sources, str(Path(packet_binding['path']).relative_to(ROOT)): packet_binding['sha256']})
    closure.update(mode='engineering_diagnostic_only', canonical_matched_policy_qualified=False, serving_scope='crossbackend engineering pilot', learner_serving_density_equivalence_qualified=False)
    closure['source_count'] = len(closure['source_sha256'])
    closure_binding = publish('postupdate26_root_launch_closure_v1.json', closure)
    template = rebind(load(REPORTS / 'postupdate23_root_binding_template_v1.json'))
    template.update(created_at_utc=created, root_launch_closure=closure_binding,
        source_sha256={**closure['source_sha256'], str(Path(closure_binding['path']).relative_to(ROOT)): closure_binding['sha256']})
    template.update(mode='engineering_diagnostic_only', canonical_matched_policy_qualified=False, serving_scope='crossbackend engineering pilot', learner_serving_density_equivalence_qualified=False)
    template['required_actual_receipts_before_template_authorization'] = candidate['execution_gates']
    template['sync_probe_manifest_template']['source_sha256'] = template['source_sha256']
    template_binding = publish('postupdate26_root_binding_template_v1.json', template)
    final = rebind(load(REPORTS / 'postupdate23_conditional_CPU_handoff_v1.json'))
    final.update(mode='engineering_diagnostic_only',canonical_matched_policy_qualified=False,serving_scope='crossbackend engineering pilot',learner_serving_density_equivalence_qualified=False,created_at_utc=created, CPU_candidate=packet_binding, CPU_checks=checked_binding,
        namespace_source_reuse=reuse_binding, root_launch_closure=closure_binding, root_binding_template=template_binding,
        runtime_contract=binding(runtime_path), engineering26_handoff=binding(handoff_path), source_count=len(template['source_sha256']),
        current_upstream_update_candidate_status={'kind': update['kind'], 'CPU_tests_passed': update['CPU_tests_passed'], 'actual_GPU_update_export_resume_verified': update['actual_GPU_update_export_resume_verified'], 'canonical_matched_policy_qualified': update['canonical_matched_policy_qualified']}, engineering_norm_runtime={key: runtime[key] for key in ENGINEERING_KEYS},
        serving_capacity_binding_present=False, pending_actual_gates=candidate['execution_gates'],
        status='conditional_CPU7_pass_engineering26_serving_pilot_no_execution_admission')
    final.pop('update26_handoff', None)
    final.pop('literal_norm_runtime', None)
    print(json.dumps(publish('postupdate26_conditional_CPU_handoff_v1.json', final)))


if __name__ == '__main__': main()
