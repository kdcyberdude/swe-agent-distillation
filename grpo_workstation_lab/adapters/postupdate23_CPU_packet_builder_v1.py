"""CPU-only postupdate23 namespace and exact literalnorm/cache metadata bindings."""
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
LITERAL_KEYS = ('native_cpu_cache_scope','native_cpu_cache_limit_bytes','literal_norm_forward',
    'literal_norm_count','literal_norm_token_chunk','literal_norm_input_gradient')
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
    pattern = r'(postupdate|POSTUPDATEACTOR|POSTUPDATESYNCPROBE|POSTUPDATEPAIREDVALIDATION|postupdateactor|postupdatesyncprobe|K6MATCHEDCASTUPDATE|K6RESTOREONLY|qat_recomputed_serial_update_v|k6_restore_only_v|qat_bf16_recomputed_policy_v|k6_matched_cast|updated|update|restore|factory|postup)19'
    return re.sub(pattern, lambda match: match.group(1) + '23', value)


def rebind(value):
    if isinstance(value, str): return namespace(value)
    if isinstance(value, list): return [rebind(item) for item in value]
    if isinstance(value, dict): return {namespace(key): rebind(item) for key, item in value.items()}
    return value


def main():
    runtime_path = REPORTS / 'k6_matched_cast23_actual_runtime_contract_CPU_v1.json'
    runtime = load(runtime_path); sys.path.insert(0, str(ADAPTERS))
    import qat_recomputed_serial_update_v23 as update23
    if runtime['kind'] != update23.CONTRACT['kind'] or any(runtime[key] != update23.CONTRACT[key] for key in LITERAL_KEYS):
        raise RuntimeError('Actual update23 literal/cache Contract differs')
    old = load(REPORTS / 'postupdate19_actor_sync_paired_validation_CPU_candidate_v1.json')
    for relative, expected in old['source_sha256'].items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Frozen19 source changed: ' + relative)
    generated = []
    for suffix in SUFFIXES:
        source = ADAPTERS / ('postupdate19_' + suffix); target = ADAPTERS / ('postupdate23_' + suffix)
        text = namespace(source.read_text())
        if suffix == 'controls_v1.py':
            text = text.replace("RUNTIME_CONTRACT_SHA = '18815c360a0197c8bf9003134834849e48365c6d7f852e16fb86068e598713f2'",
                'RUNTIME_CONTRACT_SHA = ' + repr(sha(runtime_path)))
            text = text.replace("'native_gpu_cache_scope'", "'native_gpu_cache_scope', " + ', '.join(map(repr, LITERAL_KEYS)))
        if suffix == 'CPU_checks_v1.py':
            needle = "    results.append({'check': 'exact_frozen19_native_norm_runtime_and_genuine_input_bindings', 'status': 'pass'})"
            # The prior check name is stable text, independently of namespace.
            if needle not in text: raise RuntimeError('Frozen19 focused runtime check anchor differs')
            extra = '    for key, value in ' + repr({key: runtime[key] for key in LITERAL_KEYS}) + '.items():\n        assert runtime[key] == value\n        must_reject(lambda key=key: controls.require_runtime_contract({**runtime, key: "wrong-literal-contract"}, runtime))\n'
            text = text.replace(needle, extra + needle.replace('frozen19_native', 'frozen23_literal_native'))
        ast.parse(text); write_new(target, text); generated.append(target)
    actor_path = ADAPTERS / 'postupdate23_actor_launcher_v1.py'
    actor_text = namespace((ADAPTERS / 'postupdate19_actor_launcher_v1.py').read_text()); tree = ast.parse(actor_text)
    node = next(node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == 'PINNED_SHA256' for target in node.targets))
    pins = ast.literal_eval(ast.Dict(keys=node.value.keys[1:], values=node.value.values[1:]))
    for relative in tuple(pins): pins[relative] = sha(ROOT / relative)
    for path in (ADAPTERS / 'qat_actor_native_marlin_linear_v4.py',
            ADAPTERS / 'qat_actor_literal_norm_forward_v1.py',
            ADAPTERS / 'actor93_actual_norm_audit_capture_v1.py',
            ADAPTERS / 'actor93_norm_audit_literal5376_kernel_v1.py',
            ADAPTERS / 'actor93_qkv_norm_endpoint_reference_v1.py',
            ADAPTERS / 'actor93_qkv_norm_endpoint_kernels_v1.py',
            REPORTS / 'qat_actor_literal_norm_forward_v1_CPU_candidate.json',
            REPORTS / 'qat_actor_literal_norm_forward_v1_independent_CPU_source_review_v1.json'):
        pins[str(path.relative_to(ROOT))] = sha(path)
    lines = actor_text.splitlines(keepends=True)
    lines[node.lineno - 1:node.end_lineno] = ['PINNED_SHA256 = {**frozen.PINNED_SHA256,\n'
        + ''.join('    ' + repr(key) + ': ' + repr(value) + ',\n' for key, value in pins.items()) + '}\n']
    write_new(actor_path, ''.join(lines)); generated.append(actor_path)
    checked_sources = {str(path.relative_to(ROOT)): sha(path) for path in generated + [runtime_path]}
    checks_path = REPORTS / 'postupdate23_focused_CPU_checks_v1.json'
    if checks_path.exists():
        checks = load(checks_path)
        if checks['checked_new_namespace_source_sha256'] != checked_sources: raise RuntimeError('Cached CPU checks differ')
    else:
        checked = subprocess.run([sys.executable, str(ADAPTERS / 'postupdate23_CPU_checks_v1.py')],
            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONPATH': str(ADAPTERS),
                'PYTHONDONTWRITEBYTECODE': '1', 'OMP_NUM_THREADS': '3', 'MKL_NUM_THREADS': '3'}, capture_output=True, text=True)
        if checked.returncode: raise RuntimeError(checked.stdout + checked.stderr)
        checks = json.loads(checked.stdout); checks['checked_new_namespace_source_sha256'] = checked_sources
    if checks['status'] != 'pass' or len(checks['checks']) != 7 or checks['CUDA_initialized']: raise RuntimeError('Focused CPU7 failed')
    checked_binding = publish('postupdate23_focused_CPU_checks_v1.json', checks)
    if '--prepare-only' in sys.argv:
        print(json.dumps({'CPU_checks': checked_binding, 'source_packet_sealing_pending': True, 'runtime_admission': False})); return
    update_path = REPORTS / 'qat_recomputed_serial_update_v23_CPU_candidate.json'
    restore_path = REPORTS / 'k6_restore_only_v23_CPU_candidate.json'
    handoff_path = REPORTS / 'k6_matched_cast23_conditional_CPU_handoff_v1.json'
    update, restore = load(update_path), load(restore_path); load(handoff_path)
    created = datetime.now(timezone.utc).isoformat()
    reused = []
    for suffix in ('resident_hook_v1.py', 'sync_probe_v1.py', 'capture_runner_v1.py', 'tmp_v1.py', 'activation_site_v1/sitecustomize.py'):
        source, target = (ADAPTERS / (prefix + suffix) for prefix in ('postupdate19_', 'postupdate23_'))
        if namespace(source.read_text()) != target.read_text(): raise RuntimeError('Reviewed unchanged19 body differs')
        reused.append({'frozen19_source': binding(source), 'new20_source': binding(target), 'namespace_replacement_only': True})
    reuse_binding = publish('postupdate23_focused_CPU_namespace_source_reuse_v1.json', {
        'kind': 'postupdate23_focused_CPU_namespace_source_reuse_v1', 'namespace_only_sources': reused,
        'focused_CPU_checks': checked_binding, 'prior19_handoff': binding(REPORTS / 'postupdate19_conditional_CPU_handoff_v1.json'),
        'new_independent_review_requested': False, 'literal_metadata_fields_each_tamper_checked': list(LITERAL_KEYS),
        'serving_capacity_binding_present': False, 'status': 'namespace_only_five_bodies_and_CPU7_pass'})
    sources = dict(old['source_sha256'])
    for packet in (update, restore):
        for relative, expected in packet['source_sha256'].items():
            if relative in sources and sources[relative] != expected: raise RuntimeError('Immutable pin conflict: ' + relative)
            sources[relative] = expected
    for path in generated + [Path(__file__), runtime_path, update_path, restore_path, handoff_path,
            Path(checked_binding['path']), Path(reuse_binding['path']), REPORTS / 'postupdate19_conditional_CPU_handoff_v1.json']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for relative, expected in sources.items():
        if sha(ROOT / relative) != expected: raise RuntimeError('Final source changed: ' + relative)
    candidate = rebind(old); candidate.update(created_at_utc=created, source_sha256=sources, source_count=len(sources),
        status='conditional_CPU7_pass_six_literal_fields_and_reviewed19_unchanged_logic_no_admission',
        CPU_checks=checked_binding, focused_namespace_source_reuse=reuse_binding,
        current_upstream_update_candidate_status=update['status'], conditional_update23_handoff=binding(handoff_path),
        expected_update23_runtime_contract=binding(runtime_path))
    candidate['actor']['expected_learner_literal_runtime'] = {key: runtime[key] for key in LITERAL_KEYS}
    candidate['execution_gates'][0] = 'Actual factory23 literal421norm/nativebase genuine actor251 scores pass fixed.02mean/.10max; unchanged all44754 audit beforestep'
    candidate['execution_gates'][1] = 'Actual factory23 literal421norm changed-forward full32768 BW19 on all6, finite adapter gradients and frozen base unchanged'
    packet_binding = publish('postupdate23_actor_sync_paired_validation_CPU_candidate_v1.json', candidate)
    closure = rebind(load(REPORTS / 'postupdate19_root_launch_closure_v1.json'))
    closure.update(created_at_utc=created, CPU_packet=packet_binding, conditional_update23_handoff=binding(handoff_path),
        namespace_source_reuse=reuse_binding, source_sha256={**sources, str(Path(packet_binding['path']).relative_to(ROOT)): packet_binding['sha256']})
    closure['source_count'] = len(closure['source_sha256'])
    closure_binding = publish('postupdate23_root_launch_closure_v1.json', closure)
    template = rebind(load(REPORTS / 'postupdate19_root_binding_template_v1.json'))
    template.update(created_at_utc=created, root_launch_closure=closure_binding,
        source_sha256={**closure['source_sha256'], str(Path(closure_binding['path']).relative_to(ROOT)): closure_binding['sha256']})
    template['required_actual_receipts_before_template_authorization'] = candidate['execution_gates']
    template['sync_probe_manifest_template']['source_sha256'] = template['source_sha256']
    template_binding = publish('postupdate23_root_binding_template_v1.json', template)
    final = rebind(load(REPORTS / 'postupdate19_conditional_CPU_handoff_v1.json'))
    final.update(created_at_utc=created, CPU_candidate=packet_binding, CPU_checks=checked_binding,
        namespace_source_reuse=reuse_binding, root_launch_closure=closure_binding, root_binding_template=template_binding,
        runtime_contract=binding(runtime_path), update23_handoff=binding(handoff_path), source_count=len(template['source_sha256']),
        current_upstream_update_candidate_status=update['status'], literal_norm_runtime={key: runtime[key] for key in LITERAL_KEYS},
        serving_capacity_binding_present=False, pending_actual_gates=candidate['execution_gates'],
        status='conditional_CPU7_pass_literal23_runtime_and_source_closure_no_execution_admission')
    print(json.dumps(publish('postupdate23_conditional_CPU_handoff_v1.json', final)))


if __name__ == '__main__': main()
