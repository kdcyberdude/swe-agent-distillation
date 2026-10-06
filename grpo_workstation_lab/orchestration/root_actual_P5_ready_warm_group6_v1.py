"""ROOT one-time health wait, original native qualification, original group6."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.error
import urllib.request

LAB = Path(__file__).resolve().parents[1]
OUT = LAB / 'experiments/RESUMNATIVEK6RESTOREV6P5'
TENSOR = '0afde901cc9ac80a487298d2ba77b5ab3f568f5fb9546b54f060bdaf895aa1ed'
OWNERS = {
    'RESUMHEADPP1P5A': (8050, 703498, 8500308, '620a71091d0743639e8ba6c080d1b891'),
    'RESUMHEADPP1P5B': (8051, 702975, 8500140, '1600d3c0b4654853b6179d07a758ba40'),
    'RESUMHEADPP1P5C': (8052, 702492, 8499965, '8868085936f545319916c95bf103bd37'),
    'RESUMFROZENP6': (8040, 701002, 8499639, '318be951924e4ecc8a33452c19a2ec55'),
}
PINS = {
    'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json':
        '77509dcbec3a97642405794d7f283d89ae430cef57f4f9c7d25a89ac2fa914b7',
    'reports/actual_fifth_native_update_export_fresh_resume_v1.json':
        '045390ac2e4135c917331ddecd96c17274e06d7950fed0c80cb5b929fd840490',
    'orchestration/root_matched_MLP_to_original_update5_v1.py':
        '20c0370b5de64d0154e214e58512758852e1186a9ec94ea3b07b9723644962c8',
}


def prepared():
    for relative, digest in PINS.items():
        if hashlib.sha256((LAB / relative).read_bytes()).hexdigest() != digest:
            raise RuntimeError('Fixed original source/cycle pin changed: ' + relative)
    template = json.loads((LAB / 'reports/future_original_V6_native_p5_PP1_pool_group6_ROOT_argv_template_v1.json').read_text())
    owners = {identity: json.loads((LAB / 'experiments' / identity / 'parent_owned_v1.json').read_text())
        for identity in OWNERS}
    for identity, owner in owners.items():
        if (owner['main_pid'], owner['main_start_ticks'], owner['invocation_id']) != OWNERS[identity][1:]:
            raise RuntimeError('Exact original P5 serving owner required: ' + identity)
    warm = template['ROOT_warm_qualification_argv_template']
    if warm.count('<ACTUAL_VERIFIED_P5_ADAPTER_TENSOR_SHA256>') != 1:
        raise RuntimeError('Exact one warm checkpoint substitution required')
    return template, owners, [TENSOR if value == '<ACTUAL_VERIFIED_P5_ADAPTER_TENSOR_SHA256>'
        else value for value in warm]


def main(execute=False):
    template, owners, warm = prepared()
    if not execute:
        print(json.dumps({'CPU_dry_only': True, 'runtime_actions': 0, 'exact_owners': 4,
            'next_iteration': 6, 'next_rollouts': 6})); return
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('ROOT controller requires CUDA hidden')
    import root_matched_MLP_to_original_update5_v1 as original
    environment = {**os.environ, **template['ROOT_parent_environment']}
    deadline = time.monotonic() + 1800
    last = None
    while True:
        health = {}
        for identity, owner in owners.items():
            result = subprocess.run(['systemctl', '--user', 'show', owner['unit'],
                '-p', 'ActiveState', '-p', 'MainPID', '-p', 'InvocationID'],
                capture_output=True, text=True, check=True, timeout=8)
            row = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
            stat = Path('/proc') / str(owner['main_pid']) / 'stat'
            ticks = int(stat.read_text().rsplit(')', 1)[1].split()[19]) if stat.exists() else None
            original.EPOCH = OWNERS[identity][1:]
            if original.checked_properties(row, ticks):
                raise RuntimeError('Original serving owner ended before qualification: ' + identity)
            try:
                with urllib.request.urlopen('http://127.0.0.1:' + str(OWNERS[identity][0]) + '/health', timeout=2) as response:
                    health[identity] = response.status == 200
            except (urllib.error.URLError, TimeoutError, OSError):
                health[identity] = False
        if health != last:
            print(json.dumps({'original_P5_health': health}), flush=True); last = health
        if all(health.values()): break
        if time.monotonic() >= deadline:
            raise RuntimeError('P5 health wait expired; no owner signalled')
        time.sleep(10)
    original.run_once('original_P5_native_warm_qualification', warm, OUT, environment)
    original.run_once('original_group6_launch', template['ROOT_group6_collector_argv_template'], OUT, environment)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute', action='store_true')
    main(parser.parse_args().execute)
