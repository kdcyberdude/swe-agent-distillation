"""Root preparation and one bounded independent three-4090 operation trace."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
R = Path(__file__).resolve().parents[2]
G = R / 'grpo_workstation_lab'
sys.path.insert(0, str(G / 'orchestration'))
import qatservicev90_eval_parent_support_v1 as p
import lease_run_parallel_v1 as lease
O = G / 'experiments/NATURAL17OPERATIONTRACEWORLD3V1'
S = G / 'experiments/NATURAL17OPERATIONTRACEWORLD3V1TELEMETRY1'
C = G / 'reports/qat_bf16_world3_offload_policy_v1_cpu_candidate_v2.json'
CPU = G / 'reports/world3_offload_focused_CPU_author_receipt_v1.json'
load = lambda path: json.loads(path.read_text())

def prepare():
    candidate = load(C)
    assert p.sha(C) == 'd483c02b83bd0fe44317a7cd0c981b6cea115d64a7d0ca643e10c3dde03cf3bc'
    assert candidate['actual_CPU_controls']['returncode'] == 0 and candidate['actual_CPU_controls']['tests_passed'] == 5
    assert p.sha(CPU) == '2db6b4baef3a9a44c2665b884884fa84698578b78503d1cba74820337b0ce252'
    m = load(G / 'experiments/NATURAL17HIDDENCROSSOVER2/manifest.json')
    m['id'] = 'NATURAL17OPERATIONTRACEWORLD3V1'
    m['command'] = ['/usr/bin/env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'TORCH_SHOW_CPP_STACKTRACES=1', 'TORCH_DISABLE_ADDR2LINE=1', 'QAT_LAB_GPU_LEASE=1',
        'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=2,3,4', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
        str(R / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1', '--nproc-per-node=3', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29710', str(G / 'adapters/natural17_operation_trace_world3_v1.py')]
    req = m['resource_request']
    req.update(artifact_root=str(O), cpu_threads=12, host_ram_peak_gib_estimate=84, host_ram_reserve_gib=24,
        physical_gpu_indices=[2,3,4], gpu_uuids=req['gpu_uuids'][2:5],
        per_gpu_peak_vram_gib_estimate=16, per_gpu_peak_vram_gib_estimate_by_index=[16,16,16],
        per_gpu_reserve_gib=2, ports=[29710], timeout_seconds=900, timeout_stop_seconds=90, docker_slots=0)
    m.update(factory='qat_bf16_world3_offload_policy_v1', synthetic_capacity_only=False,
        measurement='One full1485/mid1394 operation trace; compare actual183/92 scores against pinned world6 4090 reference. No gradient or optimizer.',
        original_owner_scope='Exact root-owned world3 4090 unit, 12 CPU / 108 GiB / zero swap / 900+90 seconds.',
        sequence_tokens=32768, prompt_tokens=None, action_tokens=None,
        repairs='Independent world3 pageable FSDP layer shards; root and tied head stay on GPU. Factory8 forward math unchanged.',
        review_schedule='Root focused CPU loader/trace checks and reuse unchanged source scopes; no fresh routine review gate.')
    m['source_sha256'].update(candidate['source_sha256'])
    additions = [C, CPU, Path(__file__), G/'adapters/qat_bf16_recomputed_policy_v7.py',
        G/'adapters/gemma_tiled_efficient_training_v7.py', G/'adapters/gemma_tiled_efficient_training_v6.py',
        G/'reports/world3_offload_focused_CPU_v1.stdout', G/'reports/world3_offload_focused_CPU_v1.stderr']
    for path in additions: m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    for relative, digest in m['source_sha256'].items(): assert p.sha(R / relative) == digest, relative
    O.mkdir(); S.mkdir()
    p.create(O/'manifest.json', m)
    support = load(G/'experiments/BF16CONTEXT32KBACKWARD12TELEMETRY1/manifest.json')
    support = json.loads(json.dumps(support).replace('BF16CONTEXT32KBACKWARD12', m['id']))
    support['resource_request'].update(timeout_seconds=990, timeout_stop_seconds=90)
    p.create(S/'manifest.json', support)
    p.create(O/'parent_prepared_v1.json', {'utc':datetime.now(timezone.utc).isoformat(),
        'manifest_sha256':p.sha(O/'manifest.json'),'CPU_candidate_sha256':p.sha(C),'CPU_author_receipt_sha256':p.sha(CPU),
        'optimizer_steps':0, 'numerical_qualification':False, 'not_launched':True})
    print(json.dumps({'prepared':True,'id':m['id'],'aggregate_job_and_telemetry_RAM_GiB':109,'GPU_indices':[2,3,4]}))

def launch():
    m = load(O/'manifest.json')
    previous = load(G/'experiments/BF16CONTEXT32KBACKWARD12/parent_capacity_terminal_cleanup_v1.json')
    assert previous['leases_reconciled'] and previous['original_workers_absent']
    for row in previous['original_terminal_owners']: p.terminal_owned(p.Ops(),row['owner'])
    assert p.sha(O/'manifest.json') == load(O/'parent_prepared_v1.json')['manifest_sha256']
    for relative, digest in m['source_sha256'].items(): assert p.sha(R / relative) == digest, relative
    proof_path = G/'experiments/BF16CONTEXT32KBACKWARD2/parent_actual_full_model_hash_v1.json'
    proof = load(proof_path); info = (R/proof['model_path']).stat()
    assert (info.st_dev,info.st_ino,info.st_size,info.st_mtime_ns) == (proof['device'],proof['inode'],proof['size_bytes'],proof['mtime_ns'])
    state = load(lease.STATE)
    live = [row for row in state['leases'] if p.Ops().show(row['unit'])['ActiveState'] in ('active','activating')]
    cpu = 13 + sum(row['cpu_threads'] for row in live)
    ram = 109 + sum(row['host_ram_peak_gib_estimate']+row['host_ram_reserve_gib'] for row in live)
    mem = {line.split(':')[0]:int(line.split()[1]) for line in Path('/proc/meminfo').read_text().splitlines() if line.split()[1].isdigit()}
    assert cpu <= os.cpu_count() and ram <= mem['MemTotal']/1024**2-32
    with socket.socket() as sock: sock.bind(('127.0.0.1',29710))
    p.create(O/'parent_admission_v1.json',{'utc':datetime.now(timezone.utc).isoformat(),
        'root_authorized_once':True,'manifest_sha256':p.sha(O/'manifest.json'),'CPU_candidate_sha256':p.sha(C),
        'aggregate_live_CPU':cpu,'aggregate_live_RAM_GiB':ram,'live_leases':live,
        'model_full_hash_proof_sha256':p.sha(proof_path),'optimizer_steps':0,
        'scope':'Independent paired operation trace alongside disjoint 5090 actor. CPU placement proof is diagnostic only; exact native forward reference errors remain measured, not assumed passed.'})
    for folder in (O,S):
        current = load(folder/'manifest.json')
        argv = ['/usr/bin/python3',str(G/'orchestration/lease_run_parallel_v1.py'),str(folder/'manifest.json')]
        result = subprocess.run(argv,capture_output=True,text=True,timeout=45)
        p.create(folder/'parent_launch_return_v1.json',{'command':argv,'returncode':result.returncode,'stdout':result.stdout,'stderr':result.stderr})
        assert result.returncode == 0, result.stderr
        inner = load(folder/'launch.json')
        assert inner['argv'] == lease.systemd_command(current) and inner['returncode'] == 0
        command = current['command']
        if folder == O:
            start = command.index(str(R/'benchmarks/.venv/bin/torchrun'))
            allowed = [command[start:],[str(R/'benchmarks/.venv/bin/python'),*command[start:]]]
        else: allowed = [command]
        unit = 'grpo-lab-'+current['id'].lower()+'.service'
        owner = p.identity(p.Ops(),unit,allowed,invocation=p._returned_invocation(unit,inner['stderr']))
        owner['allowed_cmdlines'] = allowed
        assert str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
        p.create(folder/'parent_owned_v1.json',owner)
    print(json.dumps({'launched_once':True,'original_owner':load(O/'parent_owned_v1.json')}))

if __name__ == '__main__':
    a = argparse.ArgumentParser(); a.add_argument('--prepare',action='store_true'); a.add_argument('--execute',action='store_true'); args=a.parse_args()
    assert args.prepare != args.execute
    prepare() if args.prepare else launch()
