"""Three cold canaries with predeclared cached-kernel choices A/B/A."""
import argparse
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import inference_adk_31b_mtp4_native as mtp
import inference_adk_31b_mtp4_isolated_history as isolated
from inference_adk_31b_mtp_history import run_child
from telemetry import Sampler

PHASES = ('A1', 'B', 'A2')
CONFIGURE = isolated.configure


def phase_spec(spec, phase):
    ports = spec['cache_control_ports']
    if set(ports) != set(PHASES) or len(set(ports.values())) != 3:
        raise ValueError('Require three distinct declared cold-engine ports')
    if phase not in PHASES:
        raise ValueError('Unknown cold-cache control phase')
    return spec | dict(cache_control_phase=phase, overrides=spec['overrides'] | dict(port=ports[phase]))


def seed_rows(spec):
    path = Path(spec['cache_control_receipt'])
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec['cache_control_receipt_sha256']:
        raise ValueError('Original closed-cache receipt changed')
    key = 'MTP4_canary_failure' if spec['cache_control_phase'] == 'B' else 'MTP4_native'
    rows = json.loads(path.read_text())['raw_rows'][key]
    if len(rows) != 130 or len({r['relative'] for r in rows}) != 130:
        raise ValueError('Require the complete original130 selected configs')
    return rows


def seed(directory, rows):
    records = []
    for row in rows:
        relative = Path(row['relative'])
        if relative.is_absolute() or '..' in relative.parts or relative.parts[:3] != ('cache', 'vllm', 'torch_compile_cache') or relative.suffix != '.best_config':
            raise ValueError('Cache input is outside the private native autotune directory')
        path = directory/relative
        if path.exists():
            raise ValueError('Refuse to overwrite an existing runtime cache')
        path.parent.mkdir(parents=True, exist_ok=True)
        # JSON is reserialized; original bytes/hashes stay in the source receipt.
        # Native cache parsing consumes the unchanged configuration and metadata.
        data = (json.dumps(row['value'])+'\n').encode()
        path.write_bytes(data)
        records.append(dict(relative=row['relative'], original_sha256=row['sha256'],
            seeded_sha256=hashlib.sha256(data).hexdigest()))
    (directory/'cache_control_seed.json').write_text(json.dumps(records, indent=2)+'\n')


def configure(benchmark, spec, cache):
    CONFIGURE(benchmark, spec, cache)
    docker = benchmark.docker_command
    def mounted(config, prepared, directory, name):
        command = docker(config, prepared, directory, name)
        seed(directory, seed_rows(spec))
        return command
    benchmark.docker_command = mounted


def screen(selected, config, directory, worker, *, clock, spec):
    result = mtp.NATIVE_SCREEN(selected, config, directory, worker, clock=clock, spec=spec)
    (directory/'mtp_bootstrap/summary.json').write_text(json.dumps(result, indent=2)+'\n')
    normalize = lambda value:{k:v for k,v in value.items() if k not in ('time_taken_ms', 'triton_cache_hash')}
    records = []
    for row in seed_rows(spec):
        path = directory/row['relative']
        try:
            data = path.read_bytes()
            actual = json.loads(data)
            records.append(dict(relative=row['relative'], sha256=hashlib.sha256(data).hexdigest(),
                value=actual, selected_config_matches=normalize(actual) == normalize(row['value'])))
        except Exception as error:
            records.append(dict(relative=row['relative'], selected_config_matches=False, error=str(error)))
    (directory/'cache_control_after_canary.json').write_text(json.dumps(records, indent=2)+'\n')
    result.update(cache_control_phase=spec['cache_control_phase'],
        seeded_selected_configs_retained=all(r['selected_config_matches'] for r in records),
        scope='Original8public/repeat canary with130 predeclared native cached kernel choices. '
              'Each phase stops at its first original loss/repeat failure. Original prompts/greedy42/'
              'natural512/standard verifier/QAT/BF16 stay; singleton admission is not enabled. '
              'No actors, quality qualification, native600s performance or default promotion.')
    (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run_phase(args, spec):
    spec = phase_spec(spec, args.phase)
    before = mtp.configure, mtp.screen
    mtp.configure, mtp.screen = configure, screen
    try: return mtp.run(args, spec)
    finally: mtp.configure, mtp.screen = before


def run(args, spec):
    from gpu_queue import UUIDS
    def stop(*args): raise KeyboardInterrupt('Cache control stopped by queue')
    previous = signal.signal(signal.SIGTERM, stop)
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output.parent/'whole_job_boards.csv'
    sampler = Sampler(path, UUIDS)
    phases, start = {}, None
    try:
        mtp.base.base.first_samples(path, UUIDS)
        start = time.monotonic()
        for phase in PHASES:
            parent = args.output/phase
            parent.mkdir()
            output = parent/'worker'
            command = [sys.executable, '-B', str(Path(__file__).resolve()), '--spec', str(args.spec),
                '--output', str(output), '--phase', phase]
            code = 0
            with (parent/'process.log').open('x') as log:
                try: run_child(command, log)
                except subprocess.CalledProcessError as error:
                    code = error.returncode
            location = json.loads((output/'campaign_location.json').read_text())
            directory = Path(location['directory'])
            summary = json.loads((directory/'summary.json').read_text())
            phases[phase] = dict(exit_code=code, directory=str(directory), summary=summary)
            if code and phase != 'B':
                raise ValueError('A control failed its original public/repeat gate')
            if code and (summary.get('completed') is not True or summary.get('initialization_and_native_MTP_proof_passed') is not False):
                raise ValueError('B failed outside the original public/repeat gate')
    finally:
        end = time.monotonic()
        try: tail = mtp.base.base.wait_for_board_tail(path, end, UUIDS)
        except Exception as error: tail = dict(failed=True, error=str(error))
        sampler.close()
        signal.signal(signal.SIGTERM, previous)
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(
            start_monotonic=start, end_monotonic=end, board_tail=tail), indent=2)+'\n')
        (args.output/'cache_control_result.json').write_text(json.dumps(dict(phases=phases,
            all_phases_finished=set(phases) == set(PHASES), promoted=False, full_quality_qualified=False,
            native_task_quality_qualified=False, sustained_50pct_qualified=False,
            scope='Predeclared coldA/B/A cache-input diagnostic. Independent regrading, cached-choice '
                  'validation and cross-cold frozen comparisons are required before inferring a cache effect. '
                  'A1/A2 failures stop the experiment; B public loss is retained as a planned negative control.'), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=PHASES)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    run_phase(args, spec) if args.phase else run(args, spec)
