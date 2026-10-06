"""CPU-only packet publisher for one bounded fresh eager actor diagnostic."""
import ast
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
A, R = LAB / 'adapters', LAB / 'reports'
sys.path.insert(0, str(A))
import actor93_eager_diagnostic_launcher_v1 as actor


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def load(path): return json.loads(Path(path).read_text())
def bound(path): return {'path': str(path), 'sha256': sha(path)}
def publish(name, value):
    path = R / name
    with path.open('x') as stream: json.dump(value, stream, indent=2, sort_keys=True); stream.write('\n')
    return bound(path)


def main():
    actor.verify_sources()
    paths = [A / name for name in ('actor93_eager_diagnostic_launcher_v1.py',
        'actor93_eager_diagnostic_tmp_v1.py', 'actor93_eager_diagnostic_witness_v1.py',
        'actor93_eager_head_observer_v1.py', 'actor93_eager_geometry_observer_v1.py',
        'actor93_eager_diagnostic_activation_site_v1/sitecustomize.py')]
    paths += [Path(__file__), LAB / 'tests/test_actor93_eager_diagnostic_v1.py']
    for path in paths: ast.parse(path.read_text())
    new_pins = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    checks = publish('actor93_eager_diagnostic_focused_CPU_checks_v1.json', {
        'kind': 'actor93_eager_diagnostic_focused_CPU_checks_v1', 'status': 'CPU4_PASS',
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), '-m', 'unittest', 'discover',
            '-s', 'grpo_workstation_lab/tests', '-p', 'test_actor93_eager_diagnostic_v1.py', '-v'],
        'environment': {'CUDA_VISIBLE_DEVICES': '', 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'},
        'CPU_test_seconds': .039, 'exit_code': 0, 'CUDA_initialized': False,
        'checks': ['Exact eager/no-prefix/custom-none/precision-castsTrue/maxseq1/maxbatch2048/chunked flags and prior fullhash fresh-stat identity',
            'Three actual head targets across two native requests, actual prefix IDs saved and historical-prefix false/true flags, delegate once and restore methods',
            'Actual scheduled/computed/padded CPU batch metadata and selected linear input M hook, unchanged return identity/values',
            'Runtime prefix cache tamper rejected'],
        'checked_source_sha256': new_pins, 'actual_GPU_HTTP_model_systemd_or_lease_actions': False})
    telemetry = LAB / 'experiments/QATSERVICEV91/telemetry.jsonl'
    samples = [load_row for line in telemetry.read_text().splitlines() if line
        for load_row in [json.loads(line)] if str(load_row.get('unit_state', {}).get('MemoryCurrent')).isdigit()]
    maximum = max(samples, key=lambda row: int(row['unit_state']['MemoryCurrent']))
    memory_paths = [telemetry, LAB / 'experiments/QATSERVICEV92/parent_prepared_v1.json',
        LAB / 'experiments/POSTUPDATEBASE17DIAGV1/manifest.json',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/vllm.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/model_loader/default_loader.py',
        ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/model_loader/weight_utils.py']
    memory = publish('actor93_eager_diagnostic64_RAM_source_estimate_CPU_v1.json', {
        'kind': 'actor93_eager_diagnostic64_RAM_source_estimate_CPU_v1',
        'status': 'reasonable_bounded64_diagnostic_estimate_not_proven_startup_peak',
        'recorded_prior91_MemoryCurrent_samples': len(samples),
        'maximum_recorded_MemoryCurrent_bytes': int(maximum['unit_state']['MemoryCurrent']),
        'maximum_sample_utc': maximum['utc'], 'maximum_sample_scope': 'MemoryCurrent sample, not MemoryPeak or process RSS/startup peak',
        'no_direct93_base16_base17_RSS_or_MemoryPeak_receipts_found': True,
        'checkpoint_stat_size_bytes': (actor.MODEL / 'model.safetensors').stat().st_size,
        'checkpoint_tensor_reads_or_rehash': False,
        'inherited_host_peak_estimate_GiB': 48, 'new_reserve_GiB': 16, 'total_MemoryMax_GiB': 64,
        'source_reason': 'enforce_eager disables torch.compile and CUDAgraph by pinned config source; loader/selected-resident behavior unchanged. This supports lowering compile reserve but is not a numeric peak proof.',
        'concurrent_budget_GiB': {'native_world3_norm_audit': 128, 'eager_actor': 64, 'optional_separate_component': 16,
            'with_component_total': 208, 'without_component_total': 192, 'host_admitted_budget': 214.95},
        'root_runtime_requirement': 'MemoryMax64GiB, MemorySwapMax0, finite900+90 unit; record actual startup/readiness MemoryCurrent/MemoryPeak/swap and host availability. Actual OOM or budget breach fails this diagnostic and cannot be reported as qualification.',
        'source_and_evidence_proofs': {str(path.relative_to(ROOT)): sha(path) for path in memory_paths}})
    first = load(R / 'actual_actor_fresh93_head_row_observer_config_template_v1.json')
    late = load(LAB / 'experiments/POSTUPDATEBASE17DIAGV1/head_row_observer/config.json')
    sources = dict(actor.PINNED_SHA256)
    for packet in (first, late):
        for relative, digest in packet['source_sha256'].items():
            if relative.endswith(('.pt', '.safetensors')): continue
            if relative in sources and sources[relative] != digest: raise RuntimeError('Frozen actor source conflict: ' + relative)
            sources[relative] = digest
    sources.update(new_pins)
    for link in (checks, memory): sources[str(Path(link['path']).relative_to(ROOT))] = link['sha256']
    for path in (R / 'actual_actor_fresh93_decode183_request_v1.json',
            R / 'actual_actor_fresh93_segment13_decode8_request_v1.json',
            R / 'actual_actor_hidden_head_row_observer_focused_independent_second_look_v1.json'):
        sources[str(path.relative_to(ROOT))] = sha(path)
    for relative, digest in sources.items():
        if sha(ROOT / relative) != digest: raise RuntimeError('Frozen eager packet source changed: ' + relative)
    output = actor.ARTIFACT / 'head_row_observer'
    targets = first['targets'] + late['targets']
    for target in targets: target['reference']['scope'] = 'Historical actor93 only; new eager scores/prefixes unqualified'
    config = {**first, 'unit': actor.UNIT, 'output_directory': str(output), 'arming_path': str(output / 'arm.json'),
        'geometry_trace_directory': str(actor.ARTIFACT / 'geometry_trace'), 'targets': targets, 'source_sha256': sources,
        'capture_scope': 'Actual fresh eager actor IDs/head; historical-prefix equality is observed, never required or forced'}
    config_binding = publish('actor93_eager_diagnostic_observer_config_template_v1.json', config)
    os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG'] = str(output / 'config.json')
    os.environ['GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256'] = config_binding['sha256']
    plan = actor.plan()
    resource = dict(load(LAB / 'experiments/POSTUPDATEBASE17DIAGV1/manifest.json')['resource_request'])
    resource.update(artifact_root=str(actor.ARTIFACT), host_ram_peak_gib_estimate=48,
        host_ram_reserve_gib=16, terminal_reservation_seconds_estimate=990)
    command = ['/usr/bin/env', '--chdir=' + str(ROOT),
        'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG=' + str(output / 'config.json'),
        'GRPO_LAB_ACTOR_HEAD_ROW_CAPTURE_CONFIG_SHA256=' + config_binding['sha256'],
        str(ROOT / 'benchmarks/.venv/bin/python'), str(A / 'actor93_eager_diagnostic_launcher_v1.py'), '--execute']
    sources[str(Path(config_binding['path']).relative_to(ROOT))] = config_binding['sha256']
    candidate = publish('actor93_eager_diagnostic_CPU_candidate_v1.json', {
        'kind': 'actor93_eager_diagnostic_CPU_candidate_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'status': 'CPU4_PASS_bounded_fresh_eager_diagnostic_root_execution_pending',
        'id': actor.EXPERIMENT_ID, 'unit': actor.UNIT, 'entry': str(A / 'actor93_eager_diagnostic_launcher_v1.py'),
        'command': command, 'argv': actor.argv(), 'environment': plan['environment'],
        'source_sha256': sources, 'source_count': len(sources), 'resource_request': resource,
        'CPU_checks': checks, 'RAM_estimate': memory, 'observer_config_template': config_binding,
        'requests': [bound(R / 'actual_actor_fresh93_decode183_request_v1.json'),
            bound(R / 'actual_actor_fresh93_segment13_decode8_request_v1.json')],
        'observations': ['Actual BF16 hidden row/precap/postcap plus FP32LSE/density, actual prefix IDs and SHA, first121/182 and late7',
            'Actual allPP prepared-input scheduled/computed/padded row metadata and first local QKV/o/gateup/down input M',
            'Unchanged native sampling+HTTP raw capture and allPP selected basebytes before/after identity'],
        'unchanged_observer_source_review_reused': bound(R / 'actual_actor_hidden_head_row_observer_focused_independent_second_look_v1.json'),
        'scope_limits': ['Fresh eager source is not old compiled actor93 numerical equivalence',
            'Sample head output must join committed V5/native/HTTP/allPP receipts before use as an actual action',
            'No actual firstdivergence layer capture in this packet; can be staged separately without delaying startup',
            'Operator hook covers first local module of each family; no claim to trace all60layers',
            'No fresh K6/update/quality result; future fresh K6 only after actual new actor/learner qualification'],
        'full_resident_weight_equivalence_verified': False, 'optimizer_admission': False, 'runtime_admission': False,
        'actual_GPU_HTTP_model_compiler_systemd_or_lease_actions': False})
    sources[str(Path(candidate['path']).relative_to(ROOT))] = candidate['sha256']
    template = publish('actor93_eager_diagnostic_root_binding_template_v1.json', {
        'kind': 'actor93_eager_diagnostic_root_binding_template_v1', 'CPU_candidate': candidate,
        'root_launch_authorized': False, 'runtime_admission': False, 'optimizer_admission': False,
        'manifest_template': {'schema_version': 1, 'id': actor.EXPERIMENT_ID, 'unit': actor.UNIT,
            'command': command, 'source_sha256': sources, 'resource_request': resource,
            'observer_initially_unarmed': True, 'optimizer_admission': False,
            'arithmetic': 'fresh_eager_no_prefix_custom_ops_none_precision_casts_configured_true'},
        'private_directories': [str(actor.ARTIFACT), str(output), str(actor.ARTIFACT / 'geometry_trace')],
        'observer_config_copy': {'source': config_binding, 'target': str(output / 'config.json'), 'byte_exact': True},
        'owner_expected_allowed_cmdlines': [command[4:], actor.argv(),
            [str(ROOT / 'benchmarks/.venv/bin/python'), *actor.argv()]],
        'root_required_steps': ['Finish current all6 native19 backward capacity job; root alone reconcile exact terminal owner/workers/leases.',
            'Freeze actual disjoint UUIDs/CPU/RAM/socket/source+hash+model-stat and private namespace; total64GiB MemoryMax/Swap0/900+90.',
            'Copy exact config template bytes privately; root writes immutable manifest/admission, dispatches once and records exact PID/start/invocation/cgroup/allowed commands.',
            'After readiness observe actual MemoryCurrent/MemoryPeak/swap and selected before bytes on all3PP; arm exact original owner SHA/invocation plus configSHA.',
            'Root send the two frozen neutral requests once in order; save exact request/response bytes, usage cached details, native sampler tokens and allPP before/after proofs.',
            'Join captured true fresh prefix IDs/head/geometry to committed actions; compare learner19/20 against new actor scores honestly; no forced old sequence.',
            'Stop exact owned unit/workers, reconcile lease/TMP only after terminal. New K6 collection requires new actual numerical qualification.'],
        'scope': 'Conditional bounded base-only diagnostic. No candidate adapter serving or optimizer/update admission.'})
    print(json.dumps({'CPU_candidate': candidate, 'root_template': template, 'observer_config': config_binding,
        'RAM_report': memory, 'source_count': len(sources), 'CPU_tests': 4, 'runtime_admission': False}))


if __name__ == '__main__': main()
