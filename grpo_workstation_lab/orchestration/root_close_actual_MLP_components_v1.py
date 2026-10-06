"""ROOT-only natural closure of two fixed GPU5 components; default read-free dry."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess

import qatservicev90_eval_parent_support_v1 as owned

LAB = Path(__file__).resolve().parents[1]
ROOT = LAB.parent
GPU5_UUID = 'GPU-1738707b-dfa6-96df-839a-a291d4272011'
PRESETS = {
    'persistent': ('PERSISTENTMLPVJPCOMPONENT5090V1', 'persistent_MLP_input_vjp_component_v1',
        '5571fc8862bcde6de1fdcd0cb53a624ff604a7008ef778a991aa06eeca3d2bbf'),
    'mlp': ('MLPDENSECACHEACTUAL5090V1', 'actual_MLP_dense_cache_BCB_v3',
        '94164ae0c98844ac606ea762bedd45ead8392c4b495df9ca5bd38b99e920ae1a')}
ORDER = ('baseline_before', 'candidate', 'baseline_after')


def require(ok, reason):
    if not ok: raise RuntimeError(reason)


def load(path): return json.loads(path.read_text())
def link(path): return {'path': str(path), 'sha256': owned.sha(path)}


def immutable_inputs(component):
    ident, packet_name, packet_sha = PRESETS[component]
    out = LAB / 'experiments' / ident
    packet_path = LAB / 'reports' / (packet_name + '_CPU_candidate.json')
    require(owned.sha(packet_path) == packet_sha, 'Exact immutable component candidate required')
    packet = load(packet_path)
    config_name = ('persistent_MLP_input_vjp_component_v1' if component == 'persistent'
        else 'actual_MLP_dense_cache_BCB_component_v3')
    config_path = LAB / 'configs' / (config_name + '.json')
    require(owned.sha(config_path) == packet['config_sha256'], 'Exact immutable component config required')
    expected = load(config_path)
    expected['source_sha256'].update({str(p.relative_to(ROOT)): owned.sha(p) for p in (packet_path, config_path)})
    manifest, owner = load(out / 'manifest.json'), load(out / 'parent_owned_v1.json')
    require(manifest == expected and manifest['id'] == ident
        and manifest['resource_request']['gpu_uuids'] == [GPU5_UUID], 'Exact manifest/source/GPU5 namespace required')
    start = manifest['command'].index(str(ROOT / 'benchmarks/.venv/bin/torchrun'))
    allowed = [manifest['command'][start:], [str(ROOT / 'benchmarks/.venv/bin/python'), *manifest['command'][start:]]]
    require(owner['unit'] == manifest['unit'] and owner['allowed_cmdlines'] == allowed and owner['cmdline'] in allowed
        and type(owner['main_pid']) is int and owner['main_pid'] > 1
        and type(owner['main_start_ticks']) is int and owner['main_start_ticks'] > 0
        and len(owner['invocation_id']) == 32 and owner['unit'] in Path(owner['control_group']).parts,
        'Exact saved dynamic owner tuple and original command required')
    admission = load(out / 'parent_admission_v1.json')
    require(admission['root_authorized_once'] is True and admission['manifest_sha256'] == owned.sha(out / 'manifest.json')
        and admission['CPU_candidate_sha256'] == packet_sha and admission['optimizer_steps'] == 0,
        'Exact source-bound ROOT admission required')
    return out, manifest, owner


def classify(component, properties, started, report, manifest, owner, manifest_sha):
    def bound(row):
        require(row['optimizer_steps'] == 0 and row['invocation_id'] == owner['invocation_id']
            and row['manifest_sha256'] == manifest_sha and row['source_sha256'] == manifest['source_sha256']
            and row['uuid'] == GPU5_UUID and row['contract'] == manifest['component_contract']
            and row['worker_pid'] == started['worker_pid'] and row['worker_start_ticks'] == started['worker_start_ticks'],
            'Exact original worker/source/zeroStep evidence required')
    bound(started)
    require(set(properties) == {'Result', 'ExecMainStatus'} and properties['ExecMainStatus'].isdigit(),
        'Actual terminal Result/exitcode required')
    if properties != {'Result': 'success', 'ExecMainStatus': '0'}:
        if report is not None: bound(report)
        return {'classification': 'runtime_failure', 'strict_component_qualified': False,
            'actual_exitcode': int(properties['ExecMainStatus'])}
    require(report is not None, 'Natural success requires completed strict or byte-failure result')
    bound(report)
    require(report['status'] in ('strict_component_pass', 'strict_component_failed')
        and type(report['strict_component_pass']) is bool
        and report['strict_component_pass'] == (report['status'] == 'strict_component_pass'), 'Actual component outcome inconsistent')
    groups = [report] if component == 'mlp' else list(report['cases'].values())
    if component == 'persistent':
        require(list(report['cases']) in (['1'], ['1', '1024'], ['1', '1024', '575']), 'Only fixed smoke/chunk/tail prefix allowed')
    flags = []
    for group in groups:
        labels = {'forward', 'input_gradient'} if component == 'mlp' else {
            'gate_input_gradient', 'up_input_gradient', 'sum_input_gradient'}
        require(set(group['runs']) == set(ORDER) and set(group['checks']) == {'candidate', 'baseline_after'}
            and all(set(pair) == labels for pair in group['checks'].values()),
            'Actual full B/candidate/B outputs required')
        flags.append(all(test['exact_equal'] and test['raw_bytes_exact']
            for pair in group['checks'].values() for test in pair.values()))
    complete = component == 'mlp' or list(report['cases']) == ['1', '1024', '575']
    require(report['strict_component_pass'] == (all(flags) and complete)
        and (all(flags) if report['strict_component_pass'] else not flags[-1] and all(flags[:-1])),
        'Prespecified strict gate/stop-at-first-byte-failure required')
    return {'classification': 'strict_component_pass' if report['strict_component_pass'] else 'strict_byte_failure',
        'strict_component_qualified': report['strict_component_pass'], 'actual_exitcode': 0}


def end_exact_lease(state, ident, owner, proof, now):
    def matches(row):
        return row.get('id') == ident and row.get('unit') == owner['unit'] and row.get('main_pid_at_launch') == str(owner['main_pid'])
    matches_lease = [row for row in state['leases'] if matches(row)]
    require(len(matches_lease) == 1 and matches_lease[0]['state_at_launch'] == 'active', 'Exact single active component lease required')
    row = matches_lease[0]
    row.update(state_at_launch='ended', ended=True, ended_utc=now, terminal_proof=proof['path'], terminal_proof_sha256=proof['sha256'])
    state['active_lab_jobs'] = [item for item in state['active_lab_jobs'] if not matches(item)]
    return row


def close(component):
    out, manifest, owner = immutable_inputs(component)
    ops = owned.Ops(); terminal = owned.terminal_owned(ops, owner)
    response = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    require(response.returncode == 0, 'Actual natural terminal properties unavailable')
    properties = dict(line.split('=', 1) for line in response.stdout.splitlines())
    started_path = out / 'rank_0_started.json'; started = load(started_path)
    result_path, failed_path = out / 'rank_0_result.json', out / 'rank_0_failed.json'
    require(not (result_path.exists() and failed_path.exists()), 'Conflicting completed and runtime-failed evidence')
    report_path = result_path if result_path.exists() else failed_path if failed_path.exists() else None
    report = load(report_path) if report_path else None
    outcome = classify(component, properties, started, report, manifest, owner, owned.sha(out / 'manifest.json'))
    require(ops.start_ticks(started['worker_pid']) != started['worker_start_ticks'], 'Original worker epoch remains live')
    raw_links = []
    if result_path.exists():
        groups = [report] if component == 'mlp' else list(report['cases'].values())
        for group in groups:
            for phase, run in group['runs'].items():
                prefix = '' if component == 'mlp' else 'M' + str(group['rows']) + '_'
                raw_path = out / (prefix + phase + '.safetensors')
                require(run['raw_tensors'] == link(raw_path), 'Actual completed raw output bytes changed')
                raw_links.append(run['raw_tensors'])
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    require(not any(line.split(',')[0].strip() == GPU5_UUID for line in apps.splitlines()), 'Selected GPU5 still has a process')
    proof_path = out / 'root_actual_natural_terminal_component_v1.json'
    owned.create(proof_path, {'kind': 'ROOT_actual_MLP_component_terminal_v1', 'UTC': datetime.now(timezone.utc).isoformat(),
        'component': component, 'original_owner': owner, 'actual_terminal': terminal, 'actual_systemd_outcome': properties,
        **outcome, 'started': link(started_path), 'actual_report': link(report_path) if report_path else None,
        'raw_outputs_rehashed': raw_links, 'original_worker_epoch_gone': True, 'selected_GPU_apps_absent': True,
        'service_actions': 0, 'optimizer_steps': 0, 'campaign_counter_mutations': 0,
        'whole_model_or_policy_qualified': False, 'half_elapsed_verified': False, 'helper_sha256': owned.sha(Path(__file__))})
    state_path = LAB / 'orchestration/state.json'
    with (LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = load(state_path)
        ended = end_exact_lease(state, out.name, owner, link(proof_path), datetime.now(timezone.utc).isoformat())
        temporary = state_path.with_name('state.' + out.name + '_component_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        closed = out / 'root_actual_exact_lease_closed_v1.json'
        owned.create(closed, {'kind': 'ROOT_actual_MLP_component_lease_closed_v1', 'original_owner': owner,
            'ended_lease': ended, 'terminal': link(proof_path), 'service_actions': 0, 'campaign_counter_mutations': 0})
    print(json.dumps({**outcome, 'terminal': link(proof_path), 'lease_close': link(closed)}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('component', choices=PRESETS); parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if not args.execute:
        print(json.dumps({'CPU_dry_only': True, 'component': args.component, 'preset': PRESETS[args.component],
            'saved_runtime_owner_required': True, 'service_actions': 0})); return
    close(args.component)

if __name__ == '__main__': main()
