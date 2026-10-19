"""Rebuild actual native residual/RMS numerical evidence after fresh CPU/component gates."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    folder = Path(__file__).parent
    root = folder.parents[1]
    sys.path.insert(0, str(folder/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    model = a.output/'model'
    commands = [
        [str(root/'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
         str(folder/'small_sft_residual_rms_capture_run.py'), '--output', str(model),
         '--candidate', 'optimized', '--attention-cache', '--resident-cache', '--repeats', '1',
         '--compressible-extension', str(a.extension)],
        [sys.executable, str(folder/'small_sft_residual_rms_actual.py'), '--output', str(model)],
    ]
    for name, command, bound in zip(('native_capture', 'actual_FP64'), commands, (210,60)):
        with (a.output/(name+'.log')).open('x') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                timeout=bound, check=True, pass_fds=descriptors)
    states = [json.loads((model/f'rank{rank}.training-state.json').read_text()) for rank in range(6)]
    if len(states[0]['tensors']) != 400 or any(s['tensors'] != states[0]['tensors'] for s in states[1:]):
        raise ValueError('All400 finite actual state replicas required')
    for rank in range(6):
        if (model/f'rank{rank}.training-state.safetensors').exists():
            raise ValueError('Model binary export policy violated')
    actual = json.loads((model/'residual-rms-actual-result.json').read_text())
    size = sum(p.stat().st_size for p in a.output.rglob('*') if p.is_file())
    if not actual['passed'] or size > 2**30:
        raise ValueError('Original actual-operand/cost gate failed')
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,
        finite_replica_state_tensors=400, model_binary_exports=0, output_bytes=size,
        scope='Actual native layer34 sampled inputs/upstream gradients; original exact native Y/dX and FP64caps for all five norm roles. No candidate model-performance or quality proof'), indent=2)+'\n')
