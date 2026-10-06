"""Close completed iteration2 and its exact owned actors before all-six compute."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
import qatservicev90_eval_parent_support_v1 as s

identities = ['FRESHHEADPP1THREEFASTAPI5ITER2B', 'RESUMHEADPP1P1A',
    'RESUMHEADPP1P1B', 'RESUMHEADPP1P1C', 'RESUMFROZENP2']
group = LAB / 'experiments' / identities[0]
assert json.loads((group / 'result.json').read_text())['status'] == 'complete_capture'
assert (group / 'native_current_head_values_v1/native_current_values.json').is_file()
ops, records = s.Ops(), []
for identity in identities:
    out = LAB / 'experiments' / identity
    owner = json.loads((out / 'parent_owned_v1.json').read_text())
    manifest = json.loads((out / 'manifest.json').read_text())
    properties = ops.run(['systemctl', '--user', 'show', owner['unit'], '-p', 'MemoryPeak',
        '-p', 'MemoryCurrent', '-p', 'MemoryMax', '-p', 'MemorySwapMax'], timeout=8)
    assert properties.returncode == 0
    action = s.stop_owned(ops, owner)
    proof = {'kind': 'root_actual_terminal_before_COMMON_cache_control_v1',
        'UTC': datetime.now(timezone.utc).isoformat(), 'original_owner': owner,
        'terminal': s.terminal_owned(ops, owner), 'action': action,
        'actual_preterminal_properties': dict(line.split('=', 1) for line in
            properties.stdout.splitlines() if '=' in line), 'source_sha256': s.sha(Path(__file__))}
    receipt = out / 'root_actual_terminal_before_COMMON_cache_control_v1.json'
    s.create(receipt, proof)
    records.append((identity, owner, receipt, manifest))
    print(json.dumps({'closed': identity, 'terminal': proof['terminal']}), flush=True)
selected = set(json.loads((LAB / 'inventory/hardware.json').read_text())['gpus'][i]['uuid'] for i in range(6))
apps = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
    '--format=csv,noheader,nounits'], text=True)
assert not any(line.split(',')[0].strip() in selected for line in apps.splitlines())
state_path = LAB / 'orchestration/state.json'
with (LAB / 'orchestration/lease.lock').open('a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    state = json.loads(state_path.read_text())
    for identity, owner, receipt, manifest in records:
        def matches(row):
            return (row.get('id') == identity and row.get('unit') == owner['unit']
                and row.get('main_pid_at_launch') == str(owner['main_pid']))
        leases = [row for row in state['leases'] if matches(row)]
        assert len(leases) == 1 and leases[0]['state_at_launch'] == 'active'
        leases[0].update(state_at_launch='ended', ended=True,
            ended_utc=datetime.now(timezone.utc).isoformat(), terminal_proof=str(receipt),
            terminal_proof_sha256=s.sha(receipt))
        state['active_lab_jobs'] = [row for row in state['active_lab_jobs'] if not matches(row)]
    temporary = state_path.with_name('state.PP1_p1_pool_close_v1.tmp')
    with temporary.open('x') as stream:
        json.dump(state, stream, indent=2, sort_keys=True); stream.write('\n')
        stream.flush(); os.fsync(stream.fileno())
    os.chmod(temporary, stat.S_IMODE(state_path.stat().st_mode)); os.replace(temporary, state_path)
for identity, owner, receipt, manifest in records:
    if 'private_TMP' not in manifest: continue
    private = Path(manifest['private_TMP']); info = private.lstat()
    assert stat.S_ISDIR(info.st_mode) and not private.is_symlink()
    assert info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700
    marker_path = private / 'root_owned_acting_v1.json'; marker = json.loads(marker_path.read_text())
    assert (marker['id'], marker['unit'], marker['invocation_id']) == (identity, owner['unit'], owner['invocation_id'])
    assert (marker['uid'], marker['device'], marker['inode']) == (info.st_uid, info.st_dev, info.st_ino)
    s.create(Path(manifest['resource_request']['artifact_root']) / 'root_actual_private_TMP_closed_v1.json',
        {'private_TMP': str(private), 'marker': marker, 'marker_sha256': s.sha(marker_path),
         'terminal_proof_sha256': s.sha(receipt)})
    shutil.rmtree(private)
print(json.dumps({'status': 'exact_owned_PP1_p1_pool_closed', 'selected_GPU_apps_absent': True}), flush=True)
