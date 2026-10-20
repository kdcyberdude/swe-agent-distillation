"""Decode the already captured compressed report; no GPU profiling retry."""
import argparse
import hashlib
import json
import os
from pathlib import Path

from small_sft62_forward_ncu import NCU, TOOL_RECORD, readout


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--profile-job', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    tool = json.loads(TOOL_RECORD.read_text())
    if hashlib.sha256(NCU.read_bytes()).hexdigest() != tool['sha256']:
        raise ValueError('Original installed profiler decoder identity required')
    original = json.loads((a.profile_job/'receipt.json').read_text())
    if original['exit_code'] != 1:
        raise ValueError('Named original postprocess failure receipt required')
    folder = a.profile_job/'worker'
    if 'Report: '+str(folder/'native_forward.ncu-repz') not in (folder/'profile.log').read_text():
        raise ValueError('Original completed compressed capture required')
    result = readout(folder, a.output)
    result.update(GPU_calls=0, original_job_exit_code=original['exit_code'],
        original_failure='Postprocess expected .ncu-rep; installed profiler produced .ncu-repz. Original receipt/raw bytes retained; no GPU rerun.')
    (a.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
