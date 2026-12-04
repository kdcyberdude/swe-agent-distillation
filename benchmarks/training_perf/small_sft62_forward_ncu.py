"""One bounded Nsight Compute diagnosis; preserve clocks/cache state and raw data."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import socket
import subprocess
import sys

from small_sft62_all_rms_counters import capability

HERE = Path(__file__).resolve().parent
NCU = Path('/home/kd/.local/opt/nvidia/nsight-compute/2026.3.1/ncu')
TOOL_RECORD = HERE.parents[1]/'benchmarks/results/training_perf/small_sft62_20261019/source_forward_NCU_tool_v1.json'


def readout(folder, output):
    reports = [folder/('native_forward'+suffix) for suffix in ('.ncu-rep', '.ncu-repz')]
    reports = [path for path in reports if path.is_file()]
    if len(reports) != 1 or reports[0].stat().st_size > 256*2**20:
        raise ValueError('One bounded raw native-kernel report required')
    report = reports[0]
    with (output/'raw.csv').open('x') as csv_file, (output/'import.log').open('x') as log:
        subprocess.run([str(NCU), '--config-file', '0', '--import', str(report), '--page', 'raw', '--csv'],
            stdout=csv_file, stderr=log, timeout=45, check=True)
    with (output/'raw.csv').open() as stream:
        wide = list(csv.DictReader(stream))
    if len(wide) != 2 or wide[0]['ID'] != '' or wide[1]['ID'] != '0':
        raise ValueError('One units row and one actual wide kernel row required')
    units, values = wide
    rows = [dict(ID='0', **{'Metric Name':name, 'Metric Unit':units[name], 'Metric Value':value})
            for name, value in values.items() if '__' in name]
    required = {'gpu__time_duration.sum', 'dram__bytes_read.sum', 'dram__bytes_write.sum'}
    if not required <= {row['Metric Name'] for row in rows}:
        raise ValueError('Actual duration and DRAM byte metrics required')
    worker = json.loads((folder/'worker.json').read_text())
    if not worker['passed']:
        raise ValueError('Actual native workload proof required')
    return dict(passed=True, worker=worker, metrics=rows,
        capability=json.loads((folder/'invocation.json').read_text())['capability'], raw_report=str(report),
        scope='One profiled native SM89 global primal. Counter replay/serialization is diagnostic; this is not whole-model timing, usefulMFU, sustained-bandwidth or hardware-limit evidence.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--capture', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    tool = json.loads(TOOL_RECORD.read_text())
    if str(NCU) != tool['path'] or hashlib.sha256(NCU.read_bytes()).hexdigest() != tool['sha256']:
        raise ValueError('Installed profiler tool changed since static admission')
    permission = capability()
    from gpu_queue import UUIDS
    sys.path.insert(0, str(HERE/'research'))
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    with socket.socket() as port_check:
        port_check.bind(('127.0.0.1', 0))
        port = port_check.getsockname()[1]
    command = [str(NCU), '--config-file', '0', '--target-processes', 'application-only',
        '--port', str(port), '--max-connections', '1', '--replay-mode', 'kernel',
        '--clock-control', 'none', '--cache-control', 'none', '--nvtx',
        '--nvtx-include', 'small_sft62_native_global_primal/', '--launch-count', '1',
        '--section', 'LaunchStats', '--section', 'SpeedOfLight', '--section', 'WarpStateStats',
        '--metrics', 'dram__bytes_read.sum,dram__bytes_write.sum,l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum',
        '--export', str(a.output/'native_forward'), sys.executable,
        str(HERE/'small_sft62_forward_ncu_worker.py'), '--output', str(a.output), '--capture', str(a.capture)]
    (a.output/'invocation.json').write_text(json.dumps(dict(command=command, capability=permission,
        scope='One marked native kernel, bounded kernel replay only, default workload clocks and caches, no driver/capability/service changes or denied retry.'), indent=2)+'\n')
    with (a.output/'profile.log').open('x') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=180,
                       check=True, pass_fds=descriptors)
    (a.output/'result.json').write_text(json.dumps(readout(a.output, a.output), indent=2)+'\n')
