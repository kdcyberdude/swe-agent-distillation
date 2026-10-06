"""ROOT-only natural stock-batch closure; default read-free dry, no qualification."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p2p_driver_isolated_stock_batch_parent_v1 as parent
import p2p_driver_isolated_stock_batch_worker_v1 as worker
import root_close_actual_MLP_components_v1 as previous


def immutable_inputs():
    p, controls, out = parent.p, parent.controls, parent.OUT
    manifest = controls.load(out / 'manifest.json')
    admission = controls.load(out / 'parent_admission_v1.json')
    expected = parent.build()
    expected['cycle_admission'] = manifest['cycle_admission']
    expected['source_sha256'].update(manifest['cycle_admission']['metadata_source_sha256'])
    review = admission['root_focused_review']
    parent.review_gate(Path(review['path']), review['sha256'])
    expected['source_sha256'][str(Path(review['path']).relative_to(parent.ROOT))] = review['sha256']
    controls.require(manifest == expected and admission['root_authorized_once'] is True
        and admission['manifest_sha256'] == p.sha(out / 'manifest.json')
        and admission['CPU_candidate_sha256'] == p.sha(parent.PACKET)
        and admission['sixth_cycle_admission'] == manifest['cycle_admission']
        and admission['optimizer_steps'] == 0 and admission['driver_changes'] == 0,
        'Exact source-bound original ROOT batch admission required')
    controls.verify_pins(manifest['source_sha256'])
    owner = controls.load(out / 'parent_owned_v1.json')
    allowed = [parent.COMMAND[parent.COMMAND.index('/usr/bin/python3'):]]
    controls.require(owner['unit'] == manifest['unit'] and owner['allowed_cmdlines'] == allowed
        and owner['cmdline'] in allowed and type(owner['main_pid']) is int and owner['main_pid'] > 1
        and type(owner['main_start_ticks']) is int and owner['main_start_ticks'] > 0
        and len(owner['invocation_id']) == 32 and owner['unit'] in Path(owner['control_group']).parts,
        'Exact original batch owner epoch and command required')
    return manifest, owner


def classify(properties, started, report, manifest, owner):
    def bound(row):
        parent.controls.require(row['kind'] == 'p2p_driver_isolated_stock_batch_v1'
            and row['worker_pid'] == owner['main_pid'] and row['worker_start_ticks'] == owner['main_start_ticks']
            and row['invocation_id'] == owner['invocation_id']
            and row['manifest_sha256'] == parent.p.sha(parent.OUT / 'manifest.json')
            and row['source_sha256'] == manifest['source_sha256']
            and row['optimizer_steps'] == 0 and row['driver_changes'] == 0,
            'Exact original stock worker/source/zero-step receipt required')
    parent.controls.require(set(properties) == {'Result', 'ExecMainStatus'}
        and properties['ExecMainStatus'].isdigit(), 'Actual natural terminal result/exitcode required')
    if started is not None: bound(started)
    if report is not None:
        bound(report)
        parent.controls.require(started is not None and report['retry_count'] == 0
            and report['unsupported_or_waived_is_pass'] is False
            and report['patched_driver_loaded_or_measured'] is False
            and report['project_speedup_measured'] is False
            and report['whole_model_or_policy_qualified'] is False,
            'Actual bounded stock receipt must preserve measurement limits')
        cases = worker.commands()
        parent.controls.require([row['name'] for row in report['cases']] == [case['name'] for case in cases],
            'Exact once-only ordered stock cases required')
        for case, row in zip(cases, report['cases']):
            if row['status'] == 'not_launched': continue
            parent.controls.require(row['argv'] == case['argv']
                and row['environment_overrides'] == case['environment']
                and row['removed_environment_keys'] == case['remove_from_child_environment'],
                'Original child argv/environment changed')
            for channel in ('stdout', 'stderr'):
                path = parent.OUT / (case['name'] + '.' + channel)
                parent.controls.require(row[channel] == previous.link(path), 'Actual child output changed')
            actual = ('timeout' if row['actual_exitcode'] is None else
                      worker.classify(case, row['actual_exitcode'], Path(row['stdout']['path']).read_text(errors='replace')))
            parent.controls.require(actual == row['status'], 'Actual child exit/output classification differs')
    success = properties == {'Result': 'success', 'ExecMainStatus': '0'}
    if success:
        parent.controls.require(report is not None and report['status'] == 'stock_empirical_batch_recorded'
            and report['stop_reason'] is None, 'Natural success requires completed stock receipt')
    else:
        parent.controls.require(report is None or report['status'] == 'stock_empirical_batch_failed',
            'Failed original unit cannot qualify a completed stock batch')
    return {'classification': 'stock_empirical_batch_recorded' if success else 'runtime_failure',
            'actual_exitcode': int(properties['ExecMainStatus']),
            'numerical_project_qualified': False, 'patched_driver_qualified': False,
            'project_speedup_measured': False}


def close():
    manifest, owner = immutable_inputs()
    p, controls, out = parent.p, parent.controls, parent.OUT
    ops = p.Ops(); terminal = p.terminal_owned(ops, owner)
    response = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    controls.require(response.returncode == 0, 'Actual natural terminal properties unavailable')
    properties = dict(line.split('=', 1) for line in response.stdout.splitlines())
    started_path, result_path = out / 'batch_started.json', out / 'batch_result.json'
    started = controls.load(started_path) if started_path.exists() else None
    report = controls.load(result_path) if result_path.exists() else None
    outcome = classify(properties, started, report, manifest, owner)
    controls.require(ops.start_ticks(owner['main_pid']) != owner['main_start_ticks'], 'Original batch worker remains live')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                   '--format=csv,noheader,nounits'], text=True, timeout=8)
    controls.require(not any(line.split(',')[0].strip() in parent.UUIDS for line in apps.splitlines()),
                     'Selected campaign GPU still has a process')
    evidence = [previous.link(path) for path in (out / 'unit.log', started_path, result_path) if path.exists()]
    for case in worker.commands():
        for suffix in ('_started.json', '_result.json', '.stdout', '.stderr'):
            path = out / (case['name'] + suffix)
            if path.exists(): evidence.append(previous.link(path))
    proof_path = out / 'root_actual_natural_terminal_stock_batch_v1.json'
    p.create(proof_path, {'kind': 'ROOT_p2p_driver_isolated_stock_batch_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
        'actual_terminal': terminal, 'actual_systemd_outcome': properties, **outcome,
        'stock_case_evidence': evidence, 'all_original_workers_gone': True,
        'selected_GPU_apps_absent': True, 'unrelated_GPU6_untouched': True,
        'service_actions': 0, 'optimizer_steps': 0, 'driver_changes': 0,
        'campaign_counter_mutations': 0, 'whole_model_or_policy_qualified': False,
        'helper_sha256': p.sha(Path(__file__))})
    with controls.lease.LOCK.open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = controls.load(controls.lease.STATE)
        ended = previous.end_exact_lease(state, parent.IDENT, owner, previous.link(proof_path),
                                        datetime.now(timezone.utc).isoformat())
        controls.lease.atomic_json(controls.lease.STATE, state)
        closed = out / 'root_actual_exact_stock_batch_lease_closed_v1.json'
        p.create(closed, {'kind': 'ROOT_p2p_driver_isolated_stock_batch_lease_closed_v1',
            'original_owner': owner, 'ended_lease': ended, 'terminal': previous.link(proof_path),
            'service_actions': 0, 'campaign_counter_mutations': 0, **outcome})
    print(json.dumps({**outcome, 'terminal': previous.link(proof_path), 'lease_close': previous.link(closed)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'id': parent.IDENT, 'saved_runtime_owner_required': True,
                          'service_actions': 0, 'numerical_project_qualified': False})); return
    close()


if __name__ == '__main__': main()
