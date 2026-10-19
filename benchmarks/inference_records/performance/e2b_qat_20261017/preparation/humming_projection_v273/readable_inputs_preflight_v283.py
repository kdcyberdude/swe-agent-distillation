"""Check all actual CPU-audit tensor inputs under the unprivileged worker user."""
import hashlib
import json
import os
from pathlib import Path

import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


if __name__ == '__main__':
    assert not torch.cuda.is_initialized()
    reference = read(HERE/'reference_input_CPU_v283.json')
    exported = read(HERE/'permission_fix_CPU_v282.json')['files']
    entries = [dict(path=reference['readable_copy'],sha256=reference['sha256'],reference=True)]
    entries += [dict(path=row['copy'],sha256=row['sha256'],reference=False) for row in exported]
    checked = []
    for entry in entries:
        path = Path(entry['path'])
        assert sha(path) == entry['sha256']
        tensors = load_file(path,device='cpu')
        assert len(tensors) == 24
        for key,value in tensors.items():
            expected = torch.int64 if entry['reference'] and key.endswith('.rows') else (
                torch.float64 if entry['reference'] else torch.bfloat16)
            assert value.device.type == 'cpu' and value.dtype == expected
        checked.append(dict(path=str(path),bytes=path.stat().st_size,sha256=entry['sha256'],
            tensor_keys=len(tensors),all_CPU=True))
    assert not torch.cuda.is_initialized()
    result = dict(passed=True,worker_uid=os.getuid(),files=checked,CUDA_initialized=False,
        source_sha256={str(Path(__file__)):sha(Path(__file__))},
        scope='Actual SHA/open/load/dtype checks for every required saved-output and FP64 reference tensor '
              'under the unprivileged CPU-worker user. No numerical error recomputation, model, GPU or performance claim.')
    with (HERE/'readable_inputs_preflight_v283.json').open('x') as stream:
        stream.write(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
