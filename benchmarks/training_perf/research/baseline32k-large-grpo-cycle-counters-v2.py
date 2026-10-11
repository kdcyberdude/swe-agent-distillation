"""Root-owned phase counters across the exclusively reserved six-card cohort.

The parent supplies its real leased descriptors, bounded spawn and ownership
gate. No process starts at import. Missing intervals remain explicit gaps.
"""
import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
BUILD = HERE / 'baseline32k-grpo-pm100-collector-v1-build'


def create(output, UUIDs, descriptors, spawn, ownership_gate, *, CPU_cores,
           max_seconds=3300, enabled=False):
    if enabled is not True or len(UUIDs) != 6 or not callable(ownership_gate) or not 0 < max_seconds <= 3300:
        raise ValueError('Root-owned actual six-card phase counter binding required')
    active, records = {}, []
    serial = 0

    def stop():
        errors = []
        for gpu, (process, record) in list(active.items()):
            try:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGINT)
                process.wait(timeout=45)
                record.update(exit_code=process.returncode, end_monotonic_seconds=time.monotonic())
                if process.returncode != 0:
                    errors.append(dict(gpu=gpu, exit_code=process.returncode))
            except Exception as error:
                errors.append(dict(gpu=gpu, error=str(error)))
            finally:
                records.append(record)
                del active[gpu]
        if errors:
            raise RuntimeError('Phase counter finalization failed: ' + json.dumps(errors))

    def start(phase, worker_identity_records):
        nonlocal serial
        stop()  # Owner changes require a fresh allowed-PID gate/counter epoch.
        allowed_pids = ownership_gate(worker_identity_records)
        if not allowed_pids or any(type(pid) is not int or pid <= 1 for pid in allowed_pids):
            raise ValueError('Actual current root/worker/declared graphics ownership required')
        epoch = serial
        serial += 1
        for gpu in range(6):
            directory = Path(output) / 'pm' / f'{phase}-epoch{epoch}-gpu{gpu}'
            directory.mkdir(parents=True, exist_ok=False)
            command = [str(BUILD / 'baseline32k-grpo-pm100-collector-v1'), '--collect',
                'gb202' if gpu in (0, 1, 5) else 'ad102', str(gpu),
                str(descriptors['global']), str(descriptors[UUIDs[gpu]]),
                ','.join(map(str, sorted(allowed_pids))), str(max_seconds), str(directory)]
            label = f'large-pm{gpu}-{epoch}'
            process, capture_path = spawn(command, CPU_cores, label, dict(
                CUDA_VISIBLE_DEVICES=UUIDs[gpu],
                LD_LIBRARY_PATH=str(BUILD)+':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64'),
                pass_fds=(descriptors['global'], descriptors[UUIDs[gpu]]))
            os.link(capture_path, directory / 'capture.jsonl')
            record = dict(gpu=gpu, phase=phase, counter_epoch=epoch, pid=process.pid,
                command=command, CPU_cores=CPU_cores, output=str(directory),
                start_monotonic_seconds=time.monotonic(), period_ns=100000000,
                actual_worker_identity_records=worker_identity_records,
                allowed_actual_PIDs=sorted(allowed_pids),
                allocation_scope='Device-wide bytes on all exclusively reserved GPUs0–5, including idle cards, declared graphics and owned observer contexts.')
            active[gpu] = process, record
            began = time.monotonic()
            while True:
                if process.poll() is not None or time.monotonic()-began >= 30:
                    raise RuntimeError('Owned passive phase counter startup failed')
                ownership_gate(worker_identity_records)
                if any('"type":"ready"' in row for row in (directory / 'capture.jsonl').read_text().splitlines()):
                    break
                time.sleep(.05)
        return dict(phase=phase, counter_epoch=epoch, all_six_ready_monotonic_seconds=time.monotonic())

    def close():
        stop()
        path = Path(output) / 'large-counter-closure.json'
        with path.open('x') as stream:
            json.dump(dict(records=records, exclusive_reservation=list(range(6)), GPU6_excluded=True,
                period_ns=100000000, allocated_dense_BF16_TF_s=1124.1,
                overhead_measured=False, whole_cycle_bandwidth_exact=False,
                scope='The parent must join actual sampled intervals and board timeline. Startup, owner-transition and interval-edge gaps remain unknown; no full-window bandwidth average may be inferred from incomplete coverage.'), stream, indent=2)
            stream.write('\n')
        return records

    return SimpleNamespace(start_phase=start, stop_phase=stop, close=close, records=records,
                           actual_counter_capture_qualified=False)


if __name__ == '__main__':
    print('{"default_off":true,"GPU_Docker_counter_processes":0,"physical_bandwidth":null}')
