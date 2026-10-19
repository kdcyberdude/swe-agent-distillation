"""Fresh unchanged residual/RMS component on physical0/2; all-six controlled lease."""
import argparse
import json
import os
from pathlib import Path

import small_sft_residual_rms_probe as parent

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != list(UUIDS):
        raise ValueError('Controlled original six-GPU reservation required')
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    a.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for device in (0,2):
        row = parent.screen(torch, device)
        rows.append(row)
        (a.output/f'device{device}.json').write_text(json.dumps(row, indent=2)+'\n')
        torch.cuda.empty_cache()
    (a.output/'result.json').write_text(json.dumps(dict(passed=True, rows=rows,
        eligible_devices=[r['device'] for r in rows if r['eligible_for_actual_input_screen']],
        scope='Original synthetic exact-byte and sampled FP64/component bracket; actual model/quality/throughput remain unqualified'), indent=2)+'\n')
