"""Launch one precision-only full forward discriminator on the three free 4090s."""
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
load = lambda path: json.loads(path.read_text())
IDENT = 'NATURAL17OPERATIONTRACEWORLD3PRECISIONV2'
O = G / 'experiments' / IDENT

def main():
    cleanup = load(G / 'experiments/NATURAL17OPROJECTIONSHAPEV1/parent_terminal_cleanup_v1.json')
    assert cleanup['leases_reconciled'] and cleanup['original_workers_absent']
    witness = G / 'reports/native_o_projection_shape_actual_readout_v1.json'
    assert load(witness)['reduction_false_full_mid_exact'] is True
    cpu = G / 'reports/world3_precision_v2_root_focused_source_receipt.json'
    controls = load(cpu)
    assert controls['syntax_check_pass'] and controls['original_paired_run_code_reused']
    for relative, digest in controls['source_sha256'].items():
        assert p.sha(R / relative) == digest
    m = load(G / 'experiments/NATURAL17OPERATIONTRACEWORLD3V1/manifest.json')
    m['id'] = IDENT
    m['command'] = ['/usr/bin/env', 'PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True',
        'TORCH_SHOW_CPP_STACKTRACES=1', 'TORCH_DISABLE_ADDR2LINE=1', 'QAT_LAB_GPU_LEASE=1',
        'CUDA_DEVICE_ORDER=PCI_BUS_ID', 'CUDA_VISIBLE_DEVICES=2,3,4', 'OMP_NUM_THREADS=4', 'MKL_NUM_THREADS=4',
        str(R / 'benchmarks/.venv/bin/torchrun'), '--nnodes=1', '--nproc-per-node=3', '--max-restarts=0',
        '--master-addr=127.0.0.1', '--master-port=29713',
        str(G / 'adapters/natural17_operation_trace_world3_precision_v2.py')]
    m['resource_request'].update(artifact_root=str(O), ports=[29713], timeout_seconds=900)
    m.update(precision_intervention={'allow_bf16_reduced_precision_reduction': False,
        'required_initial_readback': True, 'restore_initial_value': True},
        measurement='One actual full1485/mid1394 forward pair with the projection precision hypothesis. Fixed actor gate unchanged; no optimizer.',
        review_schedule='Reuse original paired trace and world3 loader checks. Root checks the narrow process-local flag wrapper.')
    for path in (cpu, witness, Path(__file__), G / 'adapters/natural17_operation_trace_world3_precision_v2.py'):
        m['source_sha256'][str(path.relative_to(R))] = p.sha(path)
    for relative, digest in m['source_sha256'].items():
        assert p.sha(R / relative) == digest, relative
    state = load(lease.STATE)
    live = [row for row in state['leases'] if p.Ops().show(row['unit'])['ActiveState'] in ('active', 'activating')]
    threads = 12 + sum(row['cpu_threads'] for row in live)
    ram = 108 + sum(row['host_ram_peak_gib_estimate'] + row['host_ram_reserve_gib'] for row in live)
    mem_kib = int(next(line for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemTotal:')).split()[1])
    assert threads <= os.cpu_count() and ram <= mem_kib / 1024**2 - 32
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 29713))
    service = load(G / 'experiments/QATSERVICEV92/parent_owned_v1.json')
    p.identity(p.Ops(), service['unit'], service['allowed_cmdlines'], invocation=service['invocation_id'])
    O.mkdir()
    p.create(O / 'manifest.json', m)
    p.create(O / 'parent_admission_v1.json', {'utc': datetime.now(timezone.utc).isoformat(),
        'root_authorized_once': True, 'manifest_sha256': p.sha(O / 'manifest.json'),
        'aggregate_live_CPU': threads, 'aggregate_live_RAM_GiB': ram,
        'optimizer_steps': 0, 'policy_numerical_qualified': False,
        'actor_original_invocation': service['invocation_id']})
    argv = ['/usr/bin/python3', str(G / 'orchestration/lease_run_parallel_v1.py'), str(O / 'manifest.json')]
    result = subprocess.run(argv, capture_output=True, text=True, timeout=45)
    p.create(O / 'parent_launch_return_v1.json', {'command': argv, 'returncode': result.returncode,
        'stdout': result.stdout, 'stderr': result.stderr})
    assert result.returncode == 0, result.stderr
    inner = load(O / 'launch.json')
    assert inner['argv'] == lease.systemd_command(m) and inner['returncode'] == 0
    start = m['command'].index(str(R / 'benchmarks/.venv/bin/torchrun'))
    allowed = [m['command'][start:], [str(R / 'benchmarks/.venv/bin/python'), *m['command'][start:]]]
    unit = 'grpo-lab-' + IDENT.lower() + '.service'
    owner = p.identity(p.Ops(), unit, allowed, invocation=p._returned_invocation(unit, inner['stderr']))
    owner['allowed_cmdlines'] = allowed
    assert str(owner['main_pid']) == json.loads(result.stdout)['main_pid_at_launch']
    p.create(O / 'parent_owned_v1.json', owner)
    print(json.dumps({'launched_once': True, 'original_owner': owner, 'aggregate_RAM_GiB': ram}))

if __name__ == '__main__':
    main()
