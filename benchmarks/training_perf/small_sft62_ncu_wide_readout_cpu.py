"""Normalize the installed profiler's wide CSV, preserving every raw metric."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess

from small_sft62_forward_ncu import NCU, TOOL_RECORD


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profile-job', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    tool = json.loads(TOOL_RECORD.read_text())
    if hashlib.sha256(NCU.read_bytes()).hexdigest() != tool['sha256']:
        raise ValueError('Original installed decoder identity required')
    folder = a.profile_job/'worker'; report = folder/'native_forward.ncu-repz'
    original = json.loads((a.profile_job/'receipt.json').read_text())
    if original['exit_code'] != 1 or 'Report: '+str(report) not in (folder/'profile.log').read_text():
        raise ValueError('Named successful capture followed by original postprocess failure required')
    with (a.output/'raw.csv').open('x') as out, (a.output/'import.log').open('x') as log:
        subprocess.run([str(NCU), '--config-file', '0', '--import', str(report), '--page', 'raw', '--csv'],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdout=out, stderr=log, timeout=45, check=True)
    with (a.output/'raw.csv').open() as stream:
        wide = list(csv.DictReader(stream))
    if len(wide) != 2 or wide[0]['ID'] != '' or wide[1]['ID'] != '0':
        raise ValueError('Exactly one units row and one actual kernel launch row required')
    units, values = wide
    required = {'gpu__time_duration.sum', 'dram__bytes_read.sum', 'dram__bytes_write.sum',
        'l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum', 'launch__registers_per_thread'}
    if not required <= values.keys():
        raise ValueError('Original native duration/byte/register counters required')
    rows = [dict(ID='0', **{'Metric Name':name, 'Metric Unit':units[name], 'Metric Value':value})
            for name, value in values.items() if '__' in name]
    worker = json.loads((folder/'worker.json').read_text())
    if not worker['passed'] or worker['physical_device'] != 2 or worker['marked_calls'] != 1:
        raise ValueError('Original complete native SM89 kernel proof required')
    result = dict(passed=True, GPU_calls=0, raw_report=str(report), raw_CSV=str(a.output/'raw.csv'),
        raw_report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(), worker=worker,
        metrics=rows, kernel={name:values[name] for name in ('ID', 'Kernel Name', 'Device', 'CC')},
        original_job_exit_code=original['exit_code'],
        original_failure='Capture succeeded16passes; postprocess expected legacy .ncu-rep/vertical CSV, while installed profiler exports .ncu-repz and wide CSV with units row. Original raw bytes/receipt unchanged; no GPU rerun.',
        scope='CPU-only exact transcription of one profiled native SM89 kernel. Default clocks/cache and16 replay passes; hardware diagnostic, no training timing, usefulMFU or hardware-limit claim.')
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
