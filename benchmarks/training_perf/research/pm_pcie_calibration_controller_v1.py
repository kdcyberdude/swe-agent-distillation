"""Inherited-lease GPU2 PCIe/DRAM pinned-copy calibration; default CPU plan only."""
import argparse
import json
import os
from pathlib import Path
import resource
import signal
import subprocess
import time

import pm_sft_controller_v1 as control
import pm_byte_collector_v2 as pilot

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MANIFEST = HERE / 'pm-pcie-calibration-gpu2-v1-manifest.json'
BUILD = HERE / 'pm_pcie_collector_v2_build'
WORKLOAD = HERE / 'pm_pcie_calibration_workload_v1.py'
COLLECTOR = BUILD / 'pm_pcie_collector_v2'
LIBRARIES = str(BUILD) + ':/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/host/target-linux-x64'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    for path, digest in manifest['runtime_required_sha256'].items():
        assert control.sha(path) == digest, f'Sealed source/library changed: {path}'
    if not args.run:
        print(json.dumps({'status': 'prepared_only', 'gpu_calls': 0, 'manifest': str(MANIFEST),
                          'max_sampling_seconds': 20, 'max_active_seconds': 30,
                          'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
              'whole_training_pcie_gb_s': None,
              'counter_order': ['dram_read', 'dram_write', 'dram_total', 'pcie_read', 'pcie_write'],
              'PCIe_scope': 'Device-wide512Bgranularity data counters; not certified wire/protocol byte count. NVML is independent20ms rate sampling.'}))
        return
    assert args.output is not None
    args.output.mkdir(parents=True, exist_ok=True)
    assert not list(args.output.iterdir()), 'Fresh worker directory required'
    cores = sorted(os.sched_getaffinity(0))
    assert len(cores) == 4, 'Queue must reserve exactly four CPU cores'
    collector_cores, workload_cores = set(cores[:2]), set(cores[2:])
    os.sched_setaffinity(0, collector_cores)
    descriptors = control.inherited_leases(control.LAB, [control.UUIDS[2]])
    fds = [descriptors[str(control.LAB / 'lease.lock')],
           descriptors[str(control.LAB / 'gpu-leases' / (control.UUIDS[2] + '.lock'))]]
    record = {'status': 'started', 'diagnostic_timing': True, 'physical_gpu': 2,
              'uuid': control.UUIDS[2], 'collector_cores': sorted(collector_cores),
              'workload_cores': sorted(workload_cores), 'source_sha256': manifest['runtime_required_sha256'],
              'whole_update_dram_gb_s': None, 'six_gpu_training_dram_gb_s': None,
              'whole_training_pcie_gb_s': None,
              'counter_order': ['dram_read', 'dram_write', 'dram_total', 'pcie_read', 'pcie_write'],
              'PCIe_scope': 'Device-wide512Bgranularity data counters; not certified wire/protocol byte count. NVML is independent20ms rate sampling.'}
    collector = workload = None
    deadline = time.monotonic() + 80
    graphics = pilot.graphics_baseline(control.sample(control.LAB), 2)
    record['baseline_graphics_pids'] = sorted(graphics)
    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': control.UUIDS[2], 'CUDA_DEVICE_ORDER': 'PCI_BUS_ID',
           'LD_LIBRARY_PATH': LIBRARIES, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2'}
    parent = os.getpid()

    def check():
        assert time.monotonic() < deadline, 'Eighty-second controller deadline'
        rss = control.process_usage(parent, collector_cores)[0]
        for process, allocation in ((collector, collector_cores), (workload, workload_cores)):
            if process and process.poll() is None:
                rss += control.process_usage(process.pid, allocation)[0]
        record['peak_observed_summed_rss_bytes'] = max(rss, record.get('peak_observed_summed_rss_bytes', 0))
        assert rss <= 8 * 1024**3, 'Eight-GiB aggregate RSS cap'

    def wait_record(process, path, kind):
        while True:
            check()
            matches = [r for r in control.read_rows(path) if r.get('type') == kind]
            if matches:
                return matches[-1]
            assert process.poll() is None, f'Child exited before {kind}: {process.returncode}'
            time.sleep(.05)

    try:
        with (args.output / 'workload.jsonl').open('x') as wo, (args.output / 'workload.stderr').open('x') as we, \
                (args.output / 'capture.jsonl').open('x') as co, (args.output / 'capture.stderr').open('x') as ce:
            command = [str(ROOT / 'benchmarks/.venv/bin/python'), str(WORKLOAD)]
            record['workload_command'] = command
            workload = subprocess.Popen(command, env=env, stdin=subprocess.PIPE, stdout=wo, stderr=we,
                pass_fds=fds, start_new_session=True, preexec_fn=lambda: control.child_caps(workload_cores, parent), text=True)
            record['workload_ready'] = wait_record(workload, args.output / 'workload.jsonl', 'workload_ready')
            before = control.sample(control.LAB)
            control.owner_gate(before, 2, graphics, {workload.pid})
            record['paused_preallocated_baseline'] = before
            command = [str(COLLECTOR), '--collect', 'ad102', '2', *(str(fd) for fd in fds),
                ','.join(map(str, sorted(graphics | {workload.pid}))), '20', str(args.output)]
            record['collector_command'] = command
            collector = subprocess.Popen(command, env=env, stdout=co, stderr=ce,
                pass_fds=fds, start_new_session=True, preexec_fn=lambda: control.child_caps(collector_cores, parent))
            record['collector_ready'] = wait_record(collector, args.output / 'capture.jsonl', 'ready')
            workload.stdin.write('go\n')
            workload.stdin.flush()
            last_check = 0.
            while workload.poll() is None:
                check()
                assert collector.poll() is None, 'Collector rejected during active reproduction; retain evidence'
                if time.monotonic() - last_check >= 1:
                    current = control.sample(control.LAB)
                    control.owner_gate(current, 2, graphics, {workload.pid}, collector.pid)
                    assert current['gpus'][2]['memory_mib'] <= before['gpus'][2]['memory_mib'] + 32
                    assert current['gpus'][2]['memory_mib'] <= 3072, 'Three-GiB total selected GPU cap'
                    last_check = time.monotonic()
                time.sleep(.05)
            assert workload.returncode == 0, 'Projection workload failed'
            record['workload_done'] = wait_record(workload, args.output / 'workload.jsonl', 'workload_done')
            if collector.poll() is None:
                os.killpg(collector.pid, signal.SIGINT)
            while collector.poll() is None:
                check()
                time.sleep(.05)
            assert collector.returncode == 0, 'PM collection rejected; no valid byte aggregate'
            record['counter_summary'] = control.collector_gate(control.read_rows(args.output / 'capture.jsonl'))
            record['status'] = 'PCIe_DRAM_copy_calibration_capture_complete'
    except BaseException as error:
        record.update(status='failed', error=str(error), valid_counter_summary=None)
        raise
    finally:
        control.stop(collector)
        control.stop(workload)
        record['collector_exit_code'] = collector.poll() if collector else None
        record['workload_exit_code'] = workload.poll() if workload else None
        own, children = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
        record['aggregate_cpu_seconds'] = own.ru_utime + own.ru_stime + children.ru_utime + children.ru_stime
        record['output_sha256'] = {str(p.resolve()): control.sha(p) for p in args.output.iterdir() if p.is_file()}
        with (args.output / 'pilot-receipt.json').open('x') as stream:
            json.dump(record, stream, indent=2)
            stream.write('\n')


if __name__ == '__main__':
    main()
