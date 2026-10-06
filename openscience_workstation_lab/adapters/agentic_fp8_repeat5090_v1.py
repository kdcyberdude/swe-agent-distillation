"""Seeded competition32k repeats on the independent three5090 GPU group."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import agentic_fp8_competition32k_v1 as screen
import agentic_fp8_first_task5090_v1 as task

ROOT, LAB = screen.ROOT, screen.LAB
CONTRACT = LAB / 'configs/agentic_repeat32k5090_contract_v1.json'
GPU_INDICES = [0, 1, 5]
GPU_UUIDS = ['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',
             'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67',
             'GPU-1738707b-dfa6-96df-839a-a291d4272011']
PORT = 8037
MARKER = 'APPROVED_AGENTIC_FP8_REPEAT32K_5090_V1'


def specification(slot):
    contract = json.loads(CONTRACT.read_text())
    rows = [{**row, **attempt} for row in contract['tasks'] for attempt in row['attempts']]
    if len(rows) != 240 or not 1 <= slot <= 240:
        raise ValueError('Exactly240 frozen repeat slots are required')
    if len({row['seed'] for row in rows}) != 240:
        raise ValueError('Repeat seeds must be distinct')
    row = rows[slot - 1]
    index = json.loads((ROOT / 'benchmarks/task_ids.json').read_text())
    if index[row['task_number'] - 1] != row['instance_id']:
        raise RuntimeError('Canonical repeat task changed')
    if screen.sha(ROOT / row['baseline_result_path']) != row['baseline_result_sha256']:
        raise RuntimeError('Frozen baseline changed')
    if screen.sha(ROOT / f"data/snapshots/{row['instance_id']}.tgz") != row['task_snapshot_sha256']:
        raise RuntimeError('Frozen snapshot changed')
    artifact = LAB / 'experiments' / row['run_id']
    manifest = LAB / 'configs' / f"{row['run_id'].lower()}.json"
    runner = [str(task.RUNNER_PYTHON), str(ROOT / 'benchmarks/run_one.py'),
        '--model', 'agentic-27b', '--harness', 'mini-swe-agent', '--instance', row['instance_id'],
        '--base-url', f'http://127.0.0.1:{PORT}/v1', '--served-model-alias', task.MODEL,
        '--context', '32768', '--max-output-tokens', '16384', '--history-mode', 'recent',
        '--temperature', '1', '--top-p', '0.95', '--seed', str(row['seed']),
        '--output-dir', str(artifact / 'episode')]
    server = list(screen.SERVER_ARGS)
    server[server.index('--port') + 1] = str(PORT)
    sources = {**screen.SOURCE_PINS,
        str(CONTRACT.relative_to(ROOT)): screen.sha(CONTRACT),
        str(Path(__file__).resolve().relative_to(ROOT)): screen.sha(Path(__file__)),
        str(Path(task.__file__).resolve().relative_to(ROOT)): screen.sha(Path(task.__file__)),
        str(Path(screen.__file__).resolve().relative_to(ROOT)): screen.sha(Path(screen.__file__)),
        'models/agentic-27b/generation_config.json': contract['generation_config_sha256'],
        row['baseline_result_path']: row['baseline_result_sha256'],
        f"data/snapshots/{row['instance_id']}.tgz": row['task_snapshot_sha256']}
    result = {'id': row['run_id'], 'slot': slot, 'canonical_task_number': row['task_number'],
        'task_id': row['instance_id'], 'seed': row['seed'], 'attempt_number': row['attempt_number'],
        'status': 'candidate_pending_independent_review', 'admission': 'candidate_pending_independent_review',
        'independent_review': None, 'source_sha256': sources, 'runner_argv': runner, 'server_argv': server,
        'command': [str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(__file__).resolve()),
                    '--execute', '--slot', str(slot)],
        'resource_request': {'artifact_root': str(artifact), 'physical_gpu_indices': GPU_INDICES,
            'gpu_uuids': GPU_UUIDS, 'ports': [PORT], 'cpu_threads': 8,
            'host_ram_peak_gib_estimate': 64, 'host_ram_reserve_gib': 32,
            'docker_slots': 1, 'disk_free_min_gib': 100, 'disk_output_quota_gib': 4,
            'per_gpu_peak_vram_gib_estimate': 26, 'per_gpu_reserve_gib': 2,
            'timeout_seconds': 15000, 'timeout_stop_seconds': 90},
        'combined_token_ceiling': 32768, 'history_mode': 'recent', 'top_k_model_default': 20,
        'model_revision': screen.MODEL_REVISION, 'max_steps': None,
        'episode_deadline_seconds': 14400, 'representation': 'online_fp8_per_channel',
        'comparison_note': contract['comparison_note']}
    return result, manifest


def owned_lease(current):
    unit = f"grpo-lab-{current['id'].lower()}.service"
    state = json.loads(task.previous.prior.base.STATE.read_text())
    rows = [row for row in state['active_lab_jobs'] if row.get('id') == current['id']]
    props = subprocess.check_output(['systemctl', '--user', 'show', unit,
        '-p', 'MainPID', '-p', 'InvocationID', '-p', 'ControlGroup'], text=True, timeout=8)
    props = dict(line.split('=', 1) for line in props.splitlines() if '=' in line)
    if (len(rows) != 1 or rows[0].get('unit') != unit or rows[0].get('gpu_uuids') != GPU_UUIDS
            or rows[0].get('ports') != [PORT] or rows[0].get('docker_slots') != 1
            or props.get('MainPID') != str(os.getpid())
            or props.get('InvocationID') != os.environ.get('INVOCATION_ID')
            or Path('/proc/self/cgroup').read_text().strip() != '0::' + props.get('ControlGroup', '')
            or rows[0].get('main_pid_at_launch') != str(os.getpid())):
        raise RuntimeError('Exact5090 repeat GPU/Docker/original process lease absent')


def gpu_rows():
    output = subprocess.check_output(['nvidia-smi', '-i', '0,1,5',
        '--query-gpu=index,uuid,memory.total,memory.used,memory.free',
        '--format=csv,noheader,nounits'], text=True, timeout=8)
    rows = [dict(zip(('index', 'uuid', 'total_mib', 'used_mib', 'free_mib'),
        [item.strip() for item in line.split(',')])) for line in output.splitlines()]
    if [row['uuid'] for row in rows] != GPU_UUIDS:
        raise RuntimeError('5090 GPU identity changed')
    return rows


def execute(slot):
    expected, path = specification(slot)
    current = json.loads(path.read_text())
    mutable = {'status', 'admission', 'independent_review'}
    if {k: v for k, v in current.items() if k not in mutable} != {k: v for k, v in expected.items() if k not in mutable}:
        raise RuntimeError('Frozen repeat manifest changed')
    review = current.get('independent_review') or {}
    report = ROOT / review['artifact_path']
    decision = json.loads(report.read_text())
    candidate = path.with_name(path.stem + '_candidate.json')
    if (current.get('admission') != 'approved_after_independent_review'
            or screen.sha(report) != review['artifact_sha256'] or decision.get('approval_marker') != MARKER
            or decision.get('candidate_manifest_sha256_by_slot', {}).get(str(slot)) != screen.sha(candidate)):
        raise RuntimeError('Exact independent repeat approval absent')
    for relative, digest in current['source_sha256'].items():
        if screen.sha(ROOT / relative) != digest:
            raise RuntimeError(f'Repeat source drift: {relative}')
    defaults = json.loads((ROOT / 'models/agentic-27b/generation_config.json').read_text())
    if defaults.get('top_k') != 20:
        raise RuntimeError('Pinned effective model top_k changed')
    task.check_runner_environment()
    screen.validate_model_shards(ROOT / 'models/agentic-27b')
    if task.replay()['status'] != 'auto_tool_protocol_pass':
        raise RuntimeError('Pinned automatic tool protocol failed')
    task.ARTIFACT = Path(current['resource_request']['artifact_root'])
    task.EPISODE, task.MANIFEST = task.ARTIFACT / 'episode', path
    task.UNIT, task.TASK_ID = f"grpo-lab-{current['id'].lower()}.service", current['task_id']
    task.PORT, task.EPISODE_DEADLINE_SECONDS = PORT, 14400
    task.SERVER_ARGS, task.SOURCE_PINS = current['server_argv'], current['source_sha256']
    task.runner_args = lambda: current['runner_argv']
    task.matched_budget = lambda r: (r.get('context_window') == 32768 and r.get('history_mode') == 'recent'
        and r.get('max_output_tokens_per_call') == 16384 and r.get('max_steps') is None
        and r.get('sampling') == {'temperature': 1.0, 'top_p': 0.95, 'seed': current['seed']})
    task.validate = lambda _: None
    task.reviewed = lambda _: None
    task.owned_lease = lambda: owned_lease(current)
    task.previous.prior.base.GPU_UUIDS = GPU_UUIDS
    task.previous.prior.base.gpu_rows = gpu_rows
    task.previous.prior.monitor = screen.monitor_with_disk
    task.execute(current)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slot', required=True, type=int)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--dry-run', action='store_true')
    mode.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.execute:
        execute(args.slot)
    else:
        value, path = specification(args.slot)
        if args.prepare:
            with path.open('x') as stream:
                stream.write(json.dumps(value, indent=2) + '\n')
            with path.with_name(path.stem + '_candidate.json').open('x') as stream:
                stream.write(path.read_text())
        else:
            print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
