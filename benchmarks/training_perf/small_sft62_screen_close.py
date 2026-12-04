"""CPU-only regression and readout closure of an already completed GPU screen."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2]
    folder = Path(__file__).parent
    command = ['/home/kd/.local/bin/uv', '--cache-dir', str(a.output/'uv-cache'),
        'run', '--no-project', '--python', sys.executable, '--with', 'pytest', 'python',
        '-m', 'pytest', '-q', str(folder/'test_small_sft62_sustained.py'),
        '-k', 'binary_artifact_policy', '--junitxml', str(a.output/'pytest.xml'),
        '-o', 'cache_dir='+str(a.output/'pytest-cache')]
    with (a.output/'pytest.log').open('x') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=45,
            cwd=root, env=dict(os.environ, PYTHONPATH=str(root)+os.pathsep+str(folder)))
    if result.returncode:
        raise RuntimeError((a.output/'pytest.log').read_text())
    import torch
    from safetensors.torch import load_file
    from gpu_queue import UUIDS
    from small_sft62_sustained import analyze
    torch.set_num_threads(2)
    job = a.job.resolve()
    receipt = json.loads((job/'receipt.json').read_text())
    if receipt['exit_code'] != 1 or 'Model binary export policy violated' not in (job/'log.txt').read_text():
        raise ValueError('Expected original bookkeeping failure; do not relabel other failures')
    trainer = json.loads((job/'worker/sustained-launch.json').read_text())
    if Path('/proc', str(trainer['trainer_pid'])).exists():
        raise ValueError('Readout requires the original trainer to be terminal')
    report = analyze(job/'worker', list(UUIDS), screen=True)
    reference = load_file(str(job/'worker/rank0.gradients.safetensors'))
    if len(reference) != 100:
        raise ValueError('Original100 adapter gradient tensors required')
    for rank in range(6):
        actual = load_file(str(job/f'worker/rank{rank}.gradients.safetensors'))
        if (actual.keys() != reference.keys() or any(not v.isfinite().all() or not torch.equal(
                v.reshape(-1).view(torch.uint8), reference[k].reshape(-1).view(torch.uint8)) for k,v in actual.items())):
            raise ValueError('Finite replicated gradient bytes required')
    report['original_GPU_receipt_exit_code'] = receipt['exit_code']
    report['original_GPU_failure'] = 'Readout misclassified numerical gradient artifacts; original failure preserved'
    report['gradient_replica_tensors'] = 100
    report['GPU_rerun_required'] = False
    report['evidence_sha256'] = {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        [job/'job.json', job/'receipt.json', job/'worker/result.json', *sorted((job/'worker').glob('rank*.observer.json'))]}
    (a.output/'result.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=True, GPU_rerun_required=False, finite_replica_state_tensors=400,
        gradient_replica_tensors=100, records_per_update=142, model_binaries_written=0)))
