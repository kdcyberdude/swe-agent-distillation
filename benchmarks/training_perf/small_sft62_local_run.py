"""Bounded native/RMS/native local-gradient diagnostic with unchanged DDP."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--CPU-job', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    receipt = json.loads((a.CPU_job/'receipt.json').read_text())
    if receipt.get('exit_code') != 0 or not json.loads((a.CPU_job/'worker/result.json').read_text())['passed']:
        raise ValueError('Actual CPU hook/checkpoint proofs required; no CUDA work admitted')
    for name, expected in json.loads((a.CPU_job/'job.json').read_text())['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-pinned source changed: '+name)
    sys.path.insert(0,str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,list(UUIDS)).values())
    cases = []
    for name, rms in (('native_before',False),('RMS',True),('native_after',False)):
        output = a.output/name
        command = [str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
            str(HERE/'small_sft62_local_worker.py'),'--output',str(output),'--extension',str(a.extension)]
        if rms:
            command.append('--rms')
        with (a.output/(name+'.log')).open('x') as log:
            subprocess.run(command,stdout=log,stderr=subprocess.STDOUT,timeout=210,check=True,pass_fds=descriptors)
        result = json.loads((output/'result.json').read_text())
        initials = {row['initial_adapter_sha256'] for row in result['per_rank']}
        if (initials != {'80f3fcfe0e7112f4b7562867410ffd6219eac5aee24baeb920ecbb431b710fd2'}
                or not result['diagnostic_timing'] or result['measured_loop']['updates'] != 1):
            raise ValueError('Original common initialization and one diagnostic update required')
        for rank in range(6):
            proof = json.loads((output/f'rank{rank}.local-capture.json').read_text())
            if not proof['complete'] or not proof['hooks_removed']:
                raise ValueError('Complete actual local/decoder diagnostic required')
        if list(output.rglob('*.training-state.safetensors')) or list(output.rglob('adapters.full.safetensors')):
            raise ValueError('Model binary export policy violated')
        cases.append(dict(name=name, all6local_gradients=True, all35decoder_boundaries=True,
            initialization_sha256=next(iter(initials)), inputs_sha256=result['inputs_sha256']))
    size = sum(p.stat().st_size for p in a.output.rglob('*') if p.is_file())
    if size > 2*2**30:
        raise ValueError('TwoGiB diagnostic evidence bound exceeded')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,cases=cases,output_bytes=size,
        scope='One common-initialization local native/RMS/native diagnostic; original globalobjective/DDP/default math/caps/Adam retained, no gradient or comm-hook replacement. CPU copies perturb timing; no performance, training-quality or MFU qualification'),indent=2)+'\n')
