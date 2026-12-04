"""One bounded unchanged six-device run for actual local33 and fast RMS inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def validate_extension(path):
    if not path.is_file() or path.suffix != '.so':
        raise ValueError('Compiled extension file required, not its build directory')
    proof = json.loads((path.parent/'result.json').read_text())
    if (not proof['passed'] or Path(proof['extension']) != path
            or hashlib.sha256(path.read_bytes()).hexdigest() != proof['extension_sha256']):
        raise ValueError('Original successful CPU extension build/hash proof required')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--CPU-job',type=Path,required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    validate_extension(a.extension)
    receipt = json.loads((a.CPU_job/'receipt.json').read_text())
    if receipt.get('exit_code') != 0 or not json.loads((a.CPU_job/'worker/result.json').read_text())['passed']:
        raise ValueError('Actual CPU observer proof required before CUDA')
    for name,expected in json.loads((a.CPU_job/'job.json').read_text())['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-pinned source changed: '+name)
    sys.path.insert(0,str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,list(UUIDS)).values())
    model = a.output/'native'
    command = [str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
        str(HERE/'small_sft62_attention_worker.py'),'--output',str(model),'--extension',str(a.extension)]
    with (a.output/'native.log').open('x') as log:
        subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=210,check=True,pass_fds=descriptors)
    result = json.loads((model/'result.json').read_text())
    if not result['diagnostic_timing'] or result['measured_loop']['updates'] != 1:
        raise ValueError('One unchanged diagnostic update required')
    for rank in range(6):
        record = json.loads((model/f'rank{rank}.attention-capture.json').read_text())
        if not record['complete'] or record['native_calls'] != 56:
            raise ValueError('Complete original local backward call count required')
        if rank in (0,2):
            q = record['tensors']['Q']['shape']
            if q != [1,(32140 if rank == 0 else 32212),8,256]:
                raise ValueError('Original natural token shape required')
        if rank == 0 and not record['RMS_complete']:
            raise ValueError('Actual fast-device layer34 RMS operands required')
    if list(model.glob('*.training-state.safetensors')) or list(model.rglob('adapters.full.safetensors')):
        raise ValueError('Model binary policy violated')
    size = sum(path.stat().st_size for path in a.output.rglob('*') if path.is_file())
    if size > 3*2**30:
        raise ValueError('ThreeGiB numerical evidence bound exceeded')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,output_bytes=size,
        scope='One unchanged native six-device warm/reset run, actual first-local backward on both GPU classes plus fast RMS samples. No new candidate, timing, global-math change or model binary export.'),indent=2)+'\n')
