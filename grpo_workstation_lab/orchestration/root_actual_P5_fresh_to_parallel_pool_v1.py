"""ROOT one-time actual fresh P5 closure, then four original serving parents."""
import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P5'
EPOCH = (695481, 8435714, '32680d9d89d9433b97c24ade46a45d2b')
TENSOR = '0afde901cc9ac80a487298d2ba77b5ab3f568f5fb9546b54f060bdaf895aa1ed'
PINS = {
    'orchestration/root_matched_MLP_to_original_update5_v1.py':
        '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8',
    'orchestration/root_close_actual_P5_fresh_restore_v1.py':
        'ff22e0c4a7a97fa5cfcef34252002ece914a81a3f310a6ba0f20d6341f18fd5c',
    'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json':
        '77509dcbec3a97642405794d7f283d89ae430cef57f4f9c7d25a89ac2fa914b7',
    'experiments/RESUMNATIVEK6RESTOREV6P5/parent_owned_v1.json':
        'd53924ded4005dbd617cb7925931fd2e8514cc2cd2a921228e9b2373f83453e3',
    'experiments/RESUMNATIVEK6UPDATE5/root_actual_complete_update_export_v1.json':
        'ea3ea663e64bd93efed317f0251cdc126b01faa260f9bfa557700da7856d58c8',
}


def prepared():
    for relative, digest in PINS.items():
        if hashlib.sha256((LAB / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Fixed actual source/owner pin changed: ' + relative)
    template = json.loads((LAB / 'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json').read_text())
    old = template['ROOT_restart_argv_template']
    if sum(argv.count('<ACTUAL_VERIFIED_P5_ADAPTER_TENSOR_SHA256>') for argv in old) != 3:
        raise RuntimeError('Exact three original checkpoint placeholders required')
    actors = [[TENSOR if value == '<ACTUAL_VERIFIED_P5_ADAPTER_TENSOR_SHA256>' else value
        for value in argv] for argv in old]
    if len(actors) != 4 or [argv[argv.index('--id') + 1] for argv in actors] != [
            'RESUMHEADPP1P5A', 'RESUMHEADPP1P5B', 'RESUMHEADPP1P5C', 'RESUMFROZENP6']:
        raise RuntimeError('Only the original four P5 parents may start')
    return template, actors


def main(execute=False):
    template, actors = prepared()
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0,
            'exact_original_fresh_owner': list(EPOCH), 'parallel_parents': 4,
            'optional_GPU5_probes_before_actor_C': 0})); return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('ROOT controller requires CUDA hidden')
    import root_matched_MLP_to_original_update5_v1 as original
    original.EPOCH = EPOCH
    owner = json.loads((OUT / 'parent_owned_v1.json').read_text())
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 1800
    while True:
        result = subprocess.run(['systemctl', '--user', 'show', owner['unit'],
            '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'],
            capture_output=True, text=True, check=True, timeout=8)
        row = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
        pid = int(row.get('MainPID', '0'))
        stat = Path('/proc') / str(pid) / 'stat'
        ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if pid and stat.exists() else None
        if original.checked_properties(row, ticks): break
        if time.monotonic() >= deadline:
            raise RuntimeError('Fresh P5 natural wait expired; no signals sent')
        time.sleep(10)
    original.run_once('original_fresh_P5_natural_closure', ['/usr/bin/python3', str(LAB /
        'orchestration/root_close_actual_P5_fresh_restore_v1.py'), '--execute'], OUT, environment)
    summary = json.loads((LAB / 'reports/actual_fifth_native_update_export_fresh_resume_v1.json').read_text())
    if not (summary['status'] == 'pass' and summary['adapter_tensor_sha256'] == TENSOR
            and summary['campaign_training_iterations_complete'] == summary['campaign_optimizer_updates_complete'] == 5
            and summary['all6_fresh_resume_exact'] is True):
        raise RuntimeError('Qualified actual fifth complete cycle required before serving')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(original.run_once, 'original_P5_start_' + label,
            argv, OUT, environment) for label, argv in zip(('A', 'B', 'C', 'frozen'), actors)]
        for future in futures: future.result()
    print(json.dumps({'original_P5_pool_loading': True, 'parallel_parents': 4,
        'next': 'Original frozen/actor readiness, native warm qualification, then original group6'}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
