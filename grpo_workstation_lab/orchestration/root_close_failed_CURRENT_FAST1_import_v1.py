"""Close only the saved FAST1 pre-builder Torch import failure; send no signals."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat

import root_close_native_CURRENT_shared_MLP_stream_cycle_v1 as original
import qatservicev90_eval_parent_support_v1 as owned


def execute():
    artifact = original.LAB / 'experiments/RESUMNATIVEK6UPDATECURRENTFAST1'
    owner = original.load(artifact / 'parent_owned_v1.json')
    manifest = original.load(artifact / 'manifest.json')
    require = original.require
    require((owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) ==
        (1004655, 11506666, '31e97e75690944fe9d3f226f9173f443'), 'Exact failed FAST1 owner required')
    require(manifest['id'] == artifact.name and manifest['unit'] == owner['unit'], 'Exact failed manifest required')
    log = artifact / 'unit.log'
    require("ModuleNotFoundError: No module named 'torch'" in log.read_text(), 'Saved Torch import failure required')
    require(not (artifact / 'updated').exists() and not list(artifact.glob('rank_*'))
        and not list((artifact / 'candidate/preclip').iterdir())
        and not (artifact / 'shared_gpu_builder_owned_v1.json').exists()
        and not (artifact / 'shared_backing_released_after_update_v1.json').exists(),
        'Failure must precede builder, training workers, gradients, and export')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    result = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    outcome = dict(line.split('=', 1) for line in result.stdout.splitlines())
    require(result.returncode == 0 and terminal['state'] == 'failed'
        and outcome == {'Result': 'exit-code', 'ExecMainStatus': '1'}, 'Exact failed terminal required')
    original.require_epochs_and_GPU_apps_gone(ops, owner, {}, manifest)
    utc = datetime.now(timezone.utc).isoformat()
    proof = artifact / 'root_actual_pre_builder_import_failure_terminal_v1.json'
    owned.create(proof, {'kind': 'ROOT_exact_CURRENT_FAST1_pre_builder_import_failure_terminal_v1',
        'UTC': utc, 'original_owner': owner, 'actual_terminal': terminal,
        'actual_systemd_outcome': outcome, 'manifest': original.link(artifact / 'manifest.json'),
        'log': original.link(log), 'original_cgroup_empty': True, 'selected_GPU_apps_absent': True,
        'builder_started': False, 'training_worker_started': False, 'optimizer_steps': 0,
        'qualification_claimed': False, 'service_actions': 0, 'helper': original.link(Path(__file__))})
    state_path = original.LAB / 'orchestration/state.json'
    with (original.LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state, ended = original.retire_exact_lease(original.load(state_path), artifact, owner, original.link(proof), utc)
        temporary = state_path.with_name('state.CURRENT_FAST1_import_failure_close_v1.tmp')
        owned.create(temporary, state)
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        receipt = artifact / 'root_actual_exact_pre_builder_failure_lease_closed_v1.json'
        owned.create(receipt, {'kind': 'ROOT_exact_CURRENT_FAST1_pre_builder_import_failure_lease_closed_v1',
            'original_owner': owner, 'ended_lease': ended, 'terminal': original.link(proof),
            'service_actions': 0, 'campaign_counter_mutations': 0})
    print(json.dumps({'terminal': original.link(proof), 'lease_close': original.link(receipt), 'qualification_claimed': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('--execute', action='store_true')
    if parser.parse_args().execute: execute()
    else: print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0, 'exact_failed_owner_only': True}))
