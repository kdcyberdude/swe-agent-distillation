"""Close the exact failed pre-start local probe; no service signals or GPU claims."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import stat
import subprocess
import root_close_actual_V8_local8767_profile_v1 as original


def execute():
    original.EXPECTED_OWNER = (816051, 9397240, '554693b0201a4749bf71fb2f68f2d8dd')
    out, manifest, owner = original.immutable_inputs('profile')
    require, owned = original.require, original.owned
    for name in ('rank_0_started.json', 'rank_0_result.json', 'rank_0_failed.json'):
        require(not (out / name).exists(), 'Only this exact pre-start failure may close')
    log = out / 'unit.log'
    require("NameError: name 'require' is not defined" in log.read_text(), 'Saved root cause required')
    ops = owned.Ops()
    terminal = owned.terminal_owned(ops, owner)
    result = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'Result', '-p', 'ExecMainStatus'], timeout=8)
    require(result.returncode == 0, 'Terminal outcome unavailable')
    properties = dict(line.split('=', 1) for line in result.stdout.splitlines())
    require(properties == {'Result': 'exit-code', 'ExecMainStatus': '1'}, 'Exact saved failure required')
    apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    require(not any(line.split(',')[0].strip() == original.GPU5_UUID for line in apps.splitlines()), 'GPU5 still occupied')
    proof = out / 'root_actual_pre_started_failure_terminal_v1.json'
    owned.create(proof, {'kind': 'ROOT_exact_local_profile_pre_started_failure_terminal_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
        'actual_terminal': terminal, 'actual_systemd_outcome': properties,
        'manifest': original.link(out / 'manifest.json'), 'log': original.link(log),
        'classification': 'pre_started_runtime_failure', 'worker_epoch_not_captured': True,
        'original_cgroup_empty': True, 'selected_GPU_apps_absent': True,
        'strict_component_qualified': False, 'service_actions': 0, 'optimizer_steps': 0,
        'half_elapsed_verified': False, 'helper_sha256': owned.sha(Path(__file__))})
    state_path = original.LAB / 'orchestration/state.json'
    with (original.LAB / 'orchestration/lease.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = original.load(state_path)
        ended = original.end_exact_lease(state, out.name, owner, original.link(proof), datetime.now(timezone.utc).isoformat())
        temporary = state_path.with_name('state.' + out.name + '_pre_started_failure_close_v1.tmp')
        with temporary.open('x') as stream:
            json.dump(state, stream, sort_keys=True, indent=2); stream.write('\n')
            stream.flush(); os.fsync(stream.fileno())
        os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
        closed = out / 'root_actual_exact_pre_started_failure_lease_closed_v1.json'
        owned.create(closed, {'kind': 'ROOT_exact_local_profile_pre_started_failure_lease_closed_v1',
            'original_owner': owner, 'ended_lease': ended, 'terminal': original.link(proof),
            'service_actions': 0, 'campaign_counter_mutations': 0})
    print(json.dumps({'strict_component_qualified': False, 'terminal': original.link(proof), 'lease_close': original.link(closed)}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        execute()
    else:
        print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0, 'exact_failed_owner_only': True}))
