"""Verify installed profiler sections and SM89 metric names without CUDA devices."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from small_sft62_forward_ncu import NCU, TOOL_RECORD


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    tool = json.loads(TOOL_RECORD.read_text())
    if hashlib.sha256(NCU.read_bytes()).hexdigest() != tool['sha256']:
        raise ValueError('Installed profiler tool differs from local immutable tool record')
    outputs = {}
    commands = dict(version=['--version'], sections=['--config-file', '0', '--list-sections'],
        metrics=['--config-file', '0', '--query-metrics-mode', 'suffix', '--chips', 'ad102',
            '--metrics', 'dram__bytes_read,dram__bytes_write,l1tex__t_bytes_pipe_lsu_mem_global_op_ld'])
    for name, options in commands.items():
        result = subprocess.run([str(NCU), *options], env=env, capture_output=True,
                                text=True, timeout=20, check=True)
        outputs[name] = result.stdout
        (a.output/(name+'.stdout')).write_text(result.stdout)
        (a.output/(name+'.stderr')).write_text(result.stderr)
    if any(name not in outputs['sections'] for name in ('LaunchStats', 'SpeedOfLight', 'WarpStateStats')):
        raise ValueError('All three installed sections required')
    if any(name not in outputs['metrics'] for name in (
            'dram__bytes_read.sum', 'dram__bytes_write.sum', 'l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum')):
        raise ValueError('All actual AD102 byte-counter names required before profiling')
    for name in ('small_sft62_forward_ncu.py', 'small_sft62_forward_ncu_worker.py'):
        path = Path(__file__).with_name(name)
        compile(path.read_text(), str(path), 'exec')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, GPU_calls=0,
        version=outputs['version'], tool=tool, scope='Installed profiler static section/AD102 metric-name and launcher syntax validation with no visible CUDA devices. Existing native-forward actual FP64 and CPU recipe proofs unchanged; no hardware profiling yet.'), indent=2)+'\n')
