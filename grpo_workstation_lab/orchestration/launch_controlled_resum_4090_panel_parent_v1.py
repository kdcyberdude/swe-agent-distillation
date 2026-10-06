"""Root-only first six controlled cells; dry mode never inspects live services."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen
ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / 'grpo_workstation_lab'
sys.path[:0] = [str(LAB / 'adapters'), str(LAB / 'orchestration')]
import controlled_resum_4090_common_v1 as c
import controlled_resum_4090_panel_entry_v1 as entry
import controlled_resum_4090_capture_runner_v1 as runner
import launch_context32k13_parent_v1 as parent
import launch_postupdate27_parallel_parent_v1 as parallel


def build():
    plan, pins = c.sources()
    for path in (Path(__file__), Path(c.__file__), Path(entry.__file__), Path(runner.__file__),
                 LAB / 'adapters/real5_capture_runner_v1.py', LAB / 'adapters/real5_capture_runner_v2.py',
                 LAB / 'adapters/real5_cleanup_v1.py', LAB / 'adapters/real5_live_witness_v1.py',
                 LAB / 'adapters/group_rollout_real5_v1.py', LAB / 'adapters/group_rollout.py',
                 LAB / 'adapters/server_identity.py', LAB / 'adapters/server_worker_identity.py',
                 ROOT / 'benchmarks/telemetry_proxy.py', Path(parent.__file__), Path(parallel.__file__),
                 LAB / 'orchestration/qatservicev90_eval_parent_support_v1.py',
                 LAB / 'orchestration/lease_run_parallel_v1.py', LAB / 'inventory/hardware.json',
                 runner.frozen.HOSTED_TRANSFORM, runner.frozen.MESSAGE_SERIALIZATION):
        pins[str(path.relative_to(ROOT))] = c.digest(path)
    cells = []
    for row in plan['episode_execution']['worker_queue'][:6]:
        cell = dict(row); argv = row['argv'][:]
        directory = Path(row['output_directory']).parent / ('attempt_%02d_seed_42' % row['order'])
        argv[1] = str(Path(runner.__file__))
        argv[argv.index('--output-dir') + 1] = str(directory)
        argv[argv.index('--server-config') + 1] = str(c.ACTOR / 'server_config.json')
        cell.update(argv=argv, output_directory=str(directory)); cells.append(cell)
    req = {'artifact_root': str(c.PANEL), 'physical_gpu_indices': [], 'gpu_uuids': [],
        'ports': [], 'cpu_threads': 4, 'host_ram_peak_gib_estimate': 12,
        'host_ram_reserve_gib': 0, 'docker_slots': 1,
        'per_gpu_peak_vram_gib_estimate': 1, 'per_gpu_reserve_gib': 0,
        'disk_free_min_gib': 50, 'disk_output_quota_gib': 8,
        'timeout_seconds': 11400, 'timeout_stop_seconds': 90, 'uses_live_service': c.ACTOR_UNIT}
    manifest = {'schema_version': 1, 'id': c.PANEL.name, 'unit': c.PANEL_UNIT,
        'command': ['/usr/bin/env', '--chdir=' + str(ROOT), 'CUDA_VISIBLE_DEVICES=',
            str(ROOT / 'benchmarks/.venv/bin/python'), str(Path(entry.__file__)),
            '--manifest', str(c.PANEL / 'manifest.json')],
        'resource_request': req, 'source_sha256': pins, 'initial_cells': cells,
        'episode_timeout_seconds': 1800, 'automatic_full_panel_expansion': False,
        'canonical_matched_policy_qualified': False, 'optimizer_admission': False,
        'expected_actor_gpu_uuids': [c.load(LAB / 'inventory/hardware.json')['gpus'][i]['uuid'] for i in (2, 3, 4)]}
    c.require(len(cells) == 6 and [x['canonical_task_number'] for x in cells] == [3, 3, 3, 4, 4, 4], 'Initial queue collision')
    c.require(len({x['output_directory'] for x in cells}) == 6 and not any('--force' in x['argv'] or '--force-resume' in x['argv'] for x in cells), 'Output/retry collision')
    return manifest


def ready_actor():
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        if (c.ACTOR / 'parent_owned_v1.json').exists():
            owner = c.load(c.ACTOR / 'parent_owned_v1.json')
            c.p.identity(c.p.Ops(), c.ACTOR_UNIT, owner['allowed_cmdlines'], invocation=owner['invocation_id'])
            try:
                with urlopen('http://127.0.0.1:8011/health', timeout=4) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
        time.sleep(3)
    else:
        raise TimeoutError('Original actor did not become ready within1800s')
    config = c.load(c.ACTOR / 'server_config.json')
    actor_manifest = c.load(c.ACTOR / 'manifest.json')
    c.require(config['argv'] == actor_manifest['actor_argv'] and config['max_model_len'] == 262144
        and config['strict_32768_resident_proof'] is False, 'Fresh research actor config differs')
    log = (c.ACTOR / 'unit.log').read_text()
    capacity = re.findall(r'GPU KV cache size:\s*([\d,]+) tokens', log)
    c.require(bool(capacity) and int(capacity[-1].replace(',', '')) >= 262144,
        'Fresh actual KV allocation does not support one262144 request')
    current = c.p.identity(c.p.Ops(), c.ACTOR_UNIT, owner['allowed_cmdlines'], invocation=owner['invocation_id'])
    c.require(all(current[k] == owner[k] for k in ('main_pid', 'main_start_ticks', 'control_group')), 'Actor changed during readiness')
    return owner, {'original_owner': owner, 'server_config_sha256': c.digest(c.ACTOR / 'server_config.json'),
        'startup_log_sha256_at_ready': c.digest(c.ACTOR / 'unit.log'), 'GPU_KV_cache_tokens': int(capacity[-1].replace(',', '')),
        'max_model_len': 262144, 'strict_32768_resident_proof': False,
        'actual_full262144_request_verified': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true'); parser.add_argument('--packet-sha')
    args = parser.parse_args(); manifest = build()
    if not args.execute:
        print(json.dumps({'status': 'CPU_default_dry_no_actions', 'initial_cells': 6,
            'tasks': [3, 4], 'source_count': len(manifest['source_sha256']),
            'resource_request': manifest['resource_request'], 'launch_admitted': False})); return
    packet_path = LAB / 'reports/controlled_resum_4090_panel_CPU_candidate_v1.json'
    packet = parent.checked(packet_path, args.packet_sha or '')
    c.require(packet['CPU_checks_passed'] == 3 and packet['CUDA_initialized'] is False, 'Focused queue CPU packet required')
    parent.verify_pins(packet['source_sha256'])
    owner, ready = ready_actor()
    manifest.update(original_actor_owner=owner, server_config_sha256=ready['server_config_sha256'])
    for name in ('manifest.json', 'parent_owned_v1.json', 'server_config.json'):
        path = c.ACTOR / name; manifest['source_sha256'][str(path.relative_to(ROOT))] = c.digest(path)
    resources = parallel.resource_preflight([manifest])
    c.PANEL.mkdir(mode=0o700)
    c.p.create(c.PANEL / 'actual_actor_startup_capacity_v1.json', ready)
    c.p.create(c.PANEL / 'manifest.json', manifest)
    c.p.create(c.PANEL / 'parent_admission_v1.json', {'root_authorized_once': True,
        'manifest_sha256': c.digest(c.PANEL / 'manifest.json'), **resources,
        'mode': 'controlled_inference_only', 'automatic_expansion': False, 'optimizer_admission': False})

    def bounds(owner):
        subprocess.run(['systemctl', '--user', 'set-property', '--runtime', c.PANEL_UNIT,
            'MemoryMax=4294967296', 'CPUQuota=200%'], check=True, capture_output=True, text=True, timeout=8)
        raw = subprocess.check_output(['systemctl', '--user', 'show', c.PANEL_UNIT,
            '-p', 'MemoryMax', '-p', 'MemorySwapMax', '-p', 'CPUQuotaPerSecUSec', '-p', 'KillMode', '-p', 'Restart'], text=True, timeout=8)
        props = dict(x.split('=', 1) for x in raw.splitlines() if '=' in x)
        c.require(props.get('MemoryMax') == '4294967296' and props.get('MemorySwapMax') == '0'
            and props.get('CPUQuotaPerSecUSec') == '2s' and props.get('KillMode') == 'control-group'
            and props.get('Restart') == 'no', 'Actual controller process bounds differ')
        c.p.create(c.PANEL / 'parent_effective_bounds_v1.json', {'original_owner': owner,
            'actual_properties': props, 'process_RAM_GiB': 4, 'process_CPU': 2,
            'Docker_slots': 1, 'Docker_RAM_GiB': 8, 'Docker_CPU': 2, 'aggregate_RAM_GiB': 12, 'aggregate_CPU': 4})

    actual_command = manifest['command'][3:]
    owned = parent.launch_owned(manifest, c.PANEL, bounds, allowed=[actual_command])
    print(json.dumps({'launched': c.PANEL.name, 'original_owner': owned,
        'episodes': 6, 'automatic_expansion': False}), flush=True)


if __name__ == '__main__':
    main()
