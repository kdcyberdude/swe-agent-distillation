"""Bounded original-primal hardware counters on two architectures, all six held."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from gpu_queue import UUIDS

SECTIONS = ('SpeedOfLight','MemoryWorkloadAnalysis','SchedulerStats','WarpStateStats',
            'Occupancy','LaunchStats','InstructionStats')


def command(root,capture,output):
    result = ['/usr/local/cuda-13/bin/ncu','--target-processes','application-only',
              '--replay-mode','kernel','--clock-control','none','--cache-control','none',
              '--nvtx','--nvtx-include','small_sft_global_forward/','--launch-count','1',
              '--export',str(output/'forward')]
    for section in SECTIONS:
        result.extend(['--section',section])
    return result+[str(root/'benchmarks/.venv/bin/python'),
        str(root/'benchmarks/training_perf/small_sft_forward_ncu_probe.py'),
        '--capture',str(capture),'--output',str(output/'probe')]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','').split(',')
    assert visible == [UUIDS[i] for i in range(6)]
    args.output.mkdir(parents=True,exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    rows = []
    for device in (0,2):
        output = args.output/f'gpu{device}'
        output.mkdir()
        invocation = command(root,args.capture,output)
        (output/'invocation.json').write_text(json.dumps(invocation,indent=2)+'\n')
        result = subprocess.run(invocation,env={**os.environ,'CUDA_VISIBLE_DEVICES':visible[device]},
                                capture_output=True,text=True,timeout=100)
        (output/'stdout').write_text(result.stdout)
        (output/'stderr').write_text(result.stderr)
        if result.returncode:
            raise RuntimeError('Original-primal NCU failed: '+result.stdout[-2000:]+result.stderr[-2000:])
        report = json.loads((output/'probe/result.json').read_text())
        assert report['passed'] and report['GPU_UUID'] == visible[device]
        assert (output/'forward.ncu-rep').is_file()
        rows.append(dict(device=device,report=report))
    size = sum(p.stat().st_size for p in args.output.rglob('*') if p.is_file())
    assert size < 2**30
    (args.output/'result.json').write_text(json.dumps(dict(passed=True,rows=rows,output_bytes=size,
        scope='Hardware counters for the exact current primal only, original outputs retained. No clock locking, cache flushing or concurrent workloads. Replay timings/counters are not full-model/sustained/MFU evidence.'),indent=2)+'\n')
