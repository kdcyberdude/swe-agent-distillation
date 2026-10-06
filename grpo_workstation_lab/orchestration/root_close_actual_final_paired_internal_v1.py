"""ROOT-only final paired collector natural closure; default read-free dry."""
import argparse
import ast
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
from types import SimpleNamespace
import stat

import root_close_actual_MLP_components_v1 as original

LAB, ROOT, owned = original.LAB, original.ROOT, original.owned
OUT = LAB / 'experiments/PAIRINTERNALFINALBOOT3A'
OWNER_SHA = '99df3fcf6843c755c255e4b87962208fb0c6e3e355ca9c57ec1e0baa50b16261'
MANIFEST_SHA = '9da55d86182b684aaa37b85b48eaee49bfe0767d87209856a070bf922c07a678'
EPOCH = (819232, 9428496, '68a710810594490f8ed344d7490388f0')
TASKS = ((63, 'fastapi_14360'), (1, 'rich_3471'))
SEEDS = (2026100600, 2026100601)
ARMS = ('unchanged_BASE', 'final_verified_six_iteration_checkpoint')
ENTRY = LAB / 'adapters/paired_internal_validation_entry_v1.py'
ENTRY_SHA = 'e3acca8de6fa46fd435c0888b18dd0e84ae50c8c9466e53ee6c8743a2a280ace'
require, load, link = original.require, original.load, original.link


def original_summary(episodes):
    require(owned.sha(ENTRY) == ENTRY_SHA, 'Original paired summary source changed')
    tree = ast.parse(ENTRY.read_text())
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'paired_summary')
    namespace = {'c': SimpleNamespace(require=require), 'v': SimpleNamespace(TASKS=TASKS, SEEDS=SEEDS, ARMS=ARMS)}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(ENTRY), 'exec'), namespace)
    return namespace['paired_summary'](episodes)


def interpret(report, manifest):
    require(report['kind'] == 'paired_internal_validation_v1' and report['planned_attempts'] == 8
        and report['terminal_attempts'] == len(report['episodes']) == 8 and report['retry_count'] == 0
        and report['validation_only'] is True and report['optimizer_admission'] is False
        and report['actual_six_iteration_completion'] == manifest['actual_six_iteration_completion'],
        'Original full eight-attempt validation-only publication required')
    for expected, actual in zip(manifest['episodes'], report['episodes']):
        require(actual['rollout_index'] == expected['attempt_index']
            and all(actual[key] == expected[key] for key in ('arm', 'task_number', 'instance_id', 'seed')),
            'Original fixed attempt/order/task/seed/arm changed')
        if actual['status'] == 'complete':
            require(actual['all_calls_strict_current_verified'] is True and actual['validation_only'] is True
                and actual['reward'] == int(actual['resolved'])
                and actual['failure_counted'] == (not actual['resolved']), 'Original resolved and unresolved strict outcomes required')
    summary = original_summary(report['episodes'])
    require(all(report[key] == value for key, value in summary.items())
        and report['failure_attempts_including_unresolved'] == sum(row['failure_counted'] for row in report['episodes']),
        'Original paired summary or retained failures changed')
    return summary


def immutable_inputs():
    manifest_path, owner_path = OUT / 'manifest.json', OUT / 'parent_owned_v1.json'
    require(owned.sha(manifest_path) == MANIFEST_SHA and owned.sha(owner_path) == OWNER_SHA,
        'Exact final paired manifest and original owner bytes required')
    manifest, owner = load(manifest_path), load(owner_path)
    argv = [str(ROOT / 'benchmarks/.venv/bin/python'), str(LAB / 'adapters/paired_internal_validation_entry_v2.py'),
        '--manifest', str(manifest_path)]
    require((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) == EPOCH
        and owner['unit'] == manifest['unit'] == 'grpo-lab-pairinternalfinalboot3a.service'
        and owner['cmdline'] == argv and owner['allowed_cmdlines'] == [argv]
        and manifest['id'] == OUT.name and manifest['resource_request']['physical_gpu_indices'] == []
        and manifest['resource_request']['gpu_uuids'] == [], 'Original collector-only owner/argv required')
    admission = load(OUT / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == MANIFEST_SHA
        and admission['optimizer_admission'] is False, 'Original ROOT final evaluation admission required')
    for name in ('paired_internal_validation_entry_v1.py', 'paired_internal_validation_entry_v2.py',
            'paired_internal_validation_common_v1.py', 'paired_internal_validation_common_v2.py'):
        path = LAB / 'adapters' / name
        require(owned.sha(path) == manifest['source_sha256'][str(path.relative_to(ROOT))], 'Original paired source changed')
    return manifest, owner


def close():
    manifest, owner = immutable_inputs()
    ops = owned.Ops(); terminal = owned.terminal_owned(ops, owner)
    response = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    require(response.returncode == 0, 'Actual natural terminal result unavailable')
    properties = dict(line.split('=', 1) for line in response.stdout.splitlines())
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(), 'Actual exitcode required')
    result_path = OUT / 'result.json'; report = load(result_path) if result_path.exists() else None
    outcome, error, strict_links = 'runtime_failure', None, []
    summary = None
    try:
        if report is not None:
            summary = interpret(report, manifest)
            for expected, actual in zip(manifest['episodes'], report['episodes']):
                if actual['status'] != 'complete': continue
                path = Path(expected['output_directory']) / 'validation_current_proofs/all_calls_strict_result.json'
                proof = load(path)
                require(proof['status'] == 'pass' and proof['optimizer_admission'] is False
                    and proof['all_original_calls'] == len(proof['per_call_strict_results']) == actual['all_agent_calls']
                    and proof['all_original_actions'] == actual['all_agent_actions'], 'Original all-call strict receipt counts changed')
                strict_links.append(link(path))
            if properties == {'Result': 'success', 'ExecMainStatus': '0'}: outcome = summary['status']
    except (KeyError, ValueError, RuntimeError, FileNotFoundError) as failure:
        error = str(failure); outcome = 'invalid_or_incomplete_publication'
    proof_path = OUT / 'root_actual_natural_terminal_paired_internal_v1.json'
    owned.create(proof_path, {'kind': 'ROOT_actual_final_paired_internal_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner, 'actual_terminal': terminal,
        'actual_systemd_outcome': properties, 'classification': outcome, 'actual_exitcode': int(properties['ExecMainStatus']),
        'complete_capture_verified': outcome == 'complete_capture', 'original_paired_summary': summary,
        'publication_validation_error': error, 'actual_report': link(result_path) if report is not None else None,
        'original_strict_count_receipts': strict_links, 'helper_sha256': owned.sha(Path(__file__)),
        'serving_owners_borrowed_and_retained': True, 'GPU_queries': 0, 'service_actions': 0,
        'optimizer_steps': 0, 'campaign_counter_mutations': 0, 'internal_holdout_only': True,
        'external_generalization_claim': False, 'quality_improvement_verified': False, 'half_elapsed_verified': False})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX); state = load(state_path)
        ended = original.end_exact_lease(state, OUT.name, owner, link(proof_path), datetime.now(timezone.utc).isoformat())
        temporary = state_path.with_name('state.' + OUT.name + '_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        closed = OUT / 'root_actual_exact_lease_closed_v1.json'
        owned.create(closed, {'kind': 'ROOT_actual_final_paired_internal_lease_closed_v1', 'original_owner': owner,
            'ended_lease': ended, 'terminal': link(proof_path), 'service_actions': 0, 'campaign_counter_mutations': 0})
    print(json.dumps({'classification': outcome, 'terminal': link(proof_path), 'lease_close': link(closed)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    if not parser.parse_args().execute:
        print(json.dumps({'CPU_dry_only': True, 'id': OUT.name, 'actual_owner': EPOCH, 'service_actions': 0})); return
    close()
if __name__ == '__main__': main()
