"""ROOT-only exact TEST84 terminal/owned cleanup; default read-free dry."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
from types import SimpleNamespace

import root_close_actual_final_paired_internal_v1 as original
from qatservicev90_cgroup_retirement_race_ops_v1 import RetirementRaceOps

LAB, ROOT, owned = original.LAB, original.ROOT, original.owned
require, load, link = original.require, original.load, original.link
OUT = LAB / 'experiments/PAIRTEST84FINALBOOT3A'
KIND = 'prospective_internal_TEST84_BASE_P6_v1'
TASKS, SEEDS, ARMS = ((84, 'fastapi_14978'),), (2026100710, 2026100711), original.ARMS
PLAN = LAB / 'reports/prospective_internal_TEST84_BASE_P6_plan_v1.json'
PLAN_SHA = '8d6e8220d27aee4f27d099a356980992a9b36bc64c693f0f7929954026cf71af'
BINDINGS = LAB / 'orchestration/actual_final_six_iteration_TEST84_bindings_v1.json'
SERVING = ('RESUMHEADPP1TEST84BASE1', 'RESUMHEADPP1TEST84CURRENT1', 'RESUMFROZENTEST84PAIR1')
TAIL = LAB / 'orchestration/root_close_actual_PP1_p1_pool_v1.py'
TAIL_SHA = '40e13a8812d5f15e7885501134a78839ef0ffccdf29c8f7b9c9aa2ab8da5c404'


def original_summary(episodes):
    require(owned.sha(original.ENTRY) == original.ENTRY_SHA, 'Original paired summary source changed')
    tree = ast.parse(original.ENTRY.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'paired_summary')
    changes = [0, 0]
    for node in ast.walk(function):
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value == 8:
            node.value = 4; changes[0] += 1
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == 'incident_cluster_count':
                    require(isinstance(value, ast.Constant) and value.value == 2, 'Original summary incident source changed')
                    value.value = 1; changes[1] += 1
    require(changes == [1, 1], 'Only exact four-rollout/one-incident summary substitutions permitted')
    namespace = {'c': SimpleNamespace(require=require), 'v': SimpleNamespace(TASKS=TASKS, SEEDS=SEEDS, ARMS=ARMS)}
    exec(compile(ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[])), __file__, 'exec'), namespace)
    return namespace['paired_summary'](episodes)


def validate_manifest(manifest):
    require(owned.sha(PLAN) == PLAN_SHA and load(ROOT / 'benchmarks/task_ids.json')[83] == 'fastapi_14978',
        'Frozen TEST84 plan and canonical task index required')
    require(manifest['id'] == OUT.name and manifest['unit'] == 'grpo-lab-pairtest84finalboot3a.service'
        and manifest['kind'] == KIND and manifest['partition'] == 'test' and manifest['test_only'] is True
        and manifest['validation_only'] is False and manifest['optimizer_admission'] is False
        and manifest['retry_count'] == 0 and manifest['parallel_attempts'] == 2
        and manifest['maximum_calls'] == 24 and manifest['episode_timeout_seconds'] == 2400
        and manifest['resource_request']['timeout_seconds'] == 9900
        and manifest['resource_request']['physical_gpu_indices'] == manifest['resource_request']['gpu_uuids'] == []
        and manifest['resource_request']['artifact_root'] == str(OUT)
        and manifest['prespecified_plan'] == {'path': str(PLAN), 'sha256': PLAN_SHA}, 'Exact test-only bounded collector required')
    order = [(84, 'fastapi_14978', seed, arm) for seed in SEEDS for arm in (ARMS if seed == SEEDS[0] else ARMS[::-1])]
    require(len(manifest['episodes']) == 4 and [(row['task_number'], row['instance_id'], row['seed'], row['arm'])
        for row in manifest['episodes']] == order, 'Exact four fixed test outcomes required')
    for index, row in enumerate(manifest['episodes']):
        require(row['attempt_index'] == index and row['output_directory'] == str(OUT / 'group' /
            ('attempt_%02d_fastapi_14978_seed_%d' % (index, row['seed']))), 'Exact four nonaliased attempt paths required')


def interpret(report, manifest):
    require(report['kind'] == KIND and report['planned_attempts'] == report['terminal_attempts'] == len(report['episodes']) == 4
        and report['retry_count'] == 0 and report['test_only'] is True and report['optimizer_admission'] is False
        and report['actual_six_iteration_completion'] == manifest['actual_six_iteration_completion'],
        'Four original test outcomes, including failures, required')
    strict_links = []
    for expected, actual in zip(manifest['episodes'], report['episodes']):
        require(actual['rollout_index'] == expected['attempt_index'] and all(actual[key] == expected[key]
            for key in ('arm', 'task_number', 'instance_id', 'seed')), 'Fixed test identity/order changed')
        run = Path(expected['output_directory'])
        published = load(run / 'collection_attempt_result_v1.json')
        require(actual == {**published, **{key: expected[key] for key in ('arm', 'task_number', 'instance_id')}},
            'Every original publication must occur once; error enrichment only')
        require(actual['failure_counted'] is True or actual['status'] == 'complete', 'Errors must remain counted failures')
        if actual['status'] != 'complete': continue
        require(actual['all_calls_strict_current_verified'] is True and actual['test_only'] is True
            and actual['validation_only'] is False and actual['reward'] == int(actual['resolved'])
            and actual['failure_counted'] == (not actual['resolved']), 'Strict complete resolved/unresolved test outcome required')
        for path, digest in actual['raw_source_sha256'].items():
            path = Path(path).resolve()
            require(path.is_relative_to(run) and owned.sha(path) == digest, 'Complete original raw bytes changed')
        path = run / 'validation_current_proofs/all_calls_strict_result.json'; proof = load(path)
        require(proof['status'] == 'pass' and proof['optimizer_admission'] is False
            and proof['all_original_calls'] == len(proof['per_call_strict_results']) == actual['all_agent_calls']
            and proof['all_original_actions'] == actual['all_agent_actions']
            and all(row['strict_selected_actions_pass'] is True
                and row['thresholds_unchanged'] == {'mean_abs': .02, 'max_abs': .1}
                for row in proof['per_call_strict_results']), 'All original native calls/actions and thresholds required')
        strict_links.append(link(path))
    summary = original_summary(report['episodes'])
    require(all(report[key] == value for key, value in summary.items())
        and report['failure_attempts_including_unresolved'] == sum(row['failure_counted'] for row in report['episodes']),
        'Exact paired test summary and all retained failures required')
    return summary, strict_links


def immutable_inputs(manifest_sha, owner_sha, bindings_sha):
    for digest in (manifest_sha, owner_sha, bindings_sha): require(re.fullmatch('[0-9a-f]{64}', digest or ''), 'Explicit actual SHA required')
    require(owned.sha(OUT / 'manifest.json') == manifest_sha and owned.sha(OUT / 'parent_owned_v1.json') == owner_sha
        and owned.sha(BINDINGS) == bindings_sha, 'Actual immutable manifest/owner/native bundle required')
    manifest, owner, bundle = load(OUT / 'manifest.json'), load(OUT / 'parent_owned_v1.json'), load(BINDINGS)
    validate_manifest(manifest)
    argv = [str(ROOT / 'benchmarks/.venv/bin/python'), str(LAB / 'adapters/paired_internal_TEST84_entry_v1.py'), '--manifest', str(OUT / 'manifest.json')]
    require(owner['unit'] == manifest['unit'] and owner['cmdline'] == argv and owner['allowed_cmdlines'] == [argv]
        and type(owner['main_pid']) is int and owner['main_pid'] > 1 and type(owner['main_start_ticks']) is int
        and owner['main_start_ticks'] > 0 and re.fullmatch('[0-9a-f]{32}', owner['invocation_id'])
        and owner['unit'] in Path(owner['control_group']).parts, 'Exact dynamic original collector epoch/argv required')
    admission = load(OUT / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == manifest_sha
        and admission['optimizer_admission'] is False and manifest['policy_bindings'] == bundle['policy_bindings']
        and manifest['native_qualifications'] == bundle['native_qualifications']
        and manifest['source_sha256'][str(BINDINGS.relative_to(ROOT))] == bindings_sha, 'Exact ROOT admission/native binding bundle required')
    for name in ('common', 'capture', 'entry', 'cleanup'):
        path = LAB / ('adapters/paired_internal_TEST84_%s_v1.py' % name)
        require(owned.sha(path) == manifest['source_sha256'][str(path.relative_to(ROOT))], 'TEST source changed')
    records = []
    for identity, physical, service in zip(SERVING, ([1], [0], [2, 3, 4]), (bundle['policy_bindings'][ARMS[0]]['acting'],
            bundle['policy_bindings'][ARMS[1]]['acting'], bundle['policy_bindings'][ARMS[0]]['summary'])):
        out = LAB / 'experiments' / identity; serving = load(out / 'parent_owned_v1.json'); serving_manifest = load(out / 'manifest.json')
        require(service['artifact_root'] == str(out) and service['original_service_owner'] == serving
            and serving['unit'] == serving_manifest['unit'] == 'grpo-lab-' + identity.lower() + '.service'
            and serving_manifest['id'] == identity and serving_manifest['resource_request']['physical_gpu_indices'] == physical
            and all(owned.sha(out / name) == manifest['source_sha256'][str((out / name).relative_to(ROOT))]
                for name in ('manifest.json', 'parent_owned_v1.json')), 'Only three exact native-qualified TEST owners permitted')
        records.append((identity, serving, out / 'root_actual_TEST84_serving_terminal_v1.json', serving_manifest))
    require(bundle['policy_bindings'][ARMS[1]]['summary'] == bundle['policy_bindings'][ARMS[0]]['summary'], 'One original shared frozen compactor required')
    return manifest, owner, records


def retire_tail(records, ops):
    require(owned.sha(TAIL) == TAIL_SHA, 'Original exact lease/private-TMP retirement source changed')
    tree = ast.parse(TAIL.read_text())
    start = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'state_path')
    tree.body = tree.body[start:]
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'state.PP1_p1_pool_close_v1.tmp': node.value = 'state.TEST84_pool_close_v1.tmp'
        elif isinstance(node, ast.Constant) and node.value == 'exact_owned_PP1_p1_pool_closed': node.value = 'exact_owned_TEST84_pool_closed'
    exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), {**globals(), 's': owned, 'records': records, 'ops': ops})


def close(manifest_sha, owner_sha, bindings_sha):
    manifest, owner, serving_records = immutable_inputs(manifest_sha, owner_sha, bindings_sha)
    ops = RetirementRaceOps(); terminal = owned.terminal_owned(ops, owner)
    response = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    require(response.returncode == 0, 'Actual natural collector outcome unavailable')
    properties = dict(line.split('=', 1) for line in response.stdout.splitlines())
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(), 'Actual exitcode required')
    result_path = OUT / 'result.json'; report = None
    outcome, error, summary, strict = 'runtime_failure', None, None, []
    try:
        report = load(result_path) if result_path.exists() else None
        if report is not None:
            summary, strict = interpret(report, manifest)
            if properties == {'Result': 'success', 'ExecMainStatus': '0'}: outcome = summary['status']
    except (KeyError, ValueError, RuntimeError, FileNotFoundError) as failure:
        error = str(failure); outcome = 'invalid_or_incomplete_publication'
    from paired_internal_TEST84_cleanup_v1 import AttemptDockerCleanup
    cleaner = AttemptDockerCleanup(manifest)
    cleanup = [cleaner(Path(row['output_directory'])) for row in manifest['episodes']]
    require(all(row['reconciled'] is True and row['owned_after'] == [] for row in cleanup), 'All four exact owned Docker paths must be empty')
    proof_path = OUT / 'root_actual_natural_terminal_TEST84_v1.json'
    owned.create(proof_path, {'kind': 'ROOT_actual_TEST84_paired_terminal_v1', 'UTC': datetime.now(timezone.utc).isoformat(),
        'original_owner': owner, 'actual_terminal': terminal, 'actual_systemd_outcome': properties,
        'classification': outcome, 'actual_exitcode': int(properties['ExecMainStatus']), 'complete_capture_verified': outcome == 'complete_capture',
        'original_paired_summary': summary, 'publication_validation_error': error,
        'actual_report': link(result_path) if result_path.exists() else None, 'original_strict_count_receipts': strict,
        'exact_attempt_Docker_cleanup': cleanup, 'helper_sha256': owned.sha(Path(__file__)), 'test_only': True,
        'optimizer_steps': 0, 'campaign_counter_mutations': 0, 'external_generalization_claim': False,
        'quality_improvement_verified': False, 'half_elapsed_verified': False})
    collector_record = (OUT.name, owner, proof_path, manifest)
    for identity, serving, receipt, _ in serving_records:
        action = owned.stop_owned(ops, serving)
        owned.create(receipt, {'kind': 'ROOT_actual_TEST84_serving_terminal_v1', 'UTC': datetime.now(timezone.utc).isoformat(),
            'original_owner': serving, 'terminal': owned.terminal_owned(ops, serving), 'action': action,
            'collector_terminal': link(proof_path), 'source_sha256': owned.sha(Path(__file__))})
    selected = {uuid for _, _, _, row in serving_records for uuid in row['resource_request']['gpu_uuids']}
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    require(not any(line.split(',')[0].strip() in selected for line in apps.splitlines()), 'TEST-owned selected GPUs still have apps')
    retire_tail([collector_record, *serving_records], ops)
    closed = OUT / 'root_actual_exact_TEST84_leases_closed_v1.json'
    owned.create(closed, {'kind': 'ROOT_actual_TEST84_owned_leases_closed_v1', 'collector_terminal': link(proof_path),
        'ended_ids': [OUT.name, *SERVING], 'serving_terminals': [link(record[2]) for record in serving_records],
        'classification': outcome, 'selected_TEST_GPU_apps_absent': True, 'GPU6_touched': False,
        'campaign_counter_mutations': 0})
    print(json.dumps({'classification': outcome, 'terminal': link(proof_path), 'lease_close': link(closed)}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    for name in ('manifest-sha', 'owner-sha', 'bindings-sha'): parser.add_argument('--' + name)
    args = parser.parse_args(argv)
    if not args.execute:
        result = {'CPU_dry_only': True, 'id': OUT.name, 'serving_ids': SERVING, 'actual_owner_pending': True, 'service_actions': 0}
        print(json.dumps(result)); return result
    close(args.manifest_sha, args.owner_sha, args.bindings_sha)


if __name__ == '__main__': main()
