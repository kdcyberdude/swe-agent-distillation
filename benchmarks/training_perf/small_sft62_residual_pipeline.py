"""One bounded lease: component→actual operands→model, with unchanged stop gates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--extension', type=Path, required=True)
    p.add_argument('--CPU-job', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    receipt = read(a.CPU_job/'receipt.json')
    if receipt.get('exit_code') != 0 or not read(a.CPU_job/'worker/result.json')['passed']:
        raise ValueError('Fresh CPU proofs required; no CUDA work admitted')
    # Match the source of the prerequisite rather than treating its label as proof.
    for name, expected in read(a.CPU_job/'job.json')['source_sha256'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-pinned source changed: '+name)
    from gpu_queue import UUIDS
    sys.path.insert(0, str(HERE/'research'))
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB, list(UUIDS)).values())
    report = dict(passed=False, phase='component', strict_milestone_qualified=False,
        GPU6_excluded=True, model_binary_exports=False)
    def save():
        (a.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')
    save()
    stages = [
        ('component', 'small_sft62_residual_probe.py', [], 110),
        ('actual', 'small_sft62_residual_actual.py', ['--extension', str(a.extension)], 285),
        ('model', 'small_sft62_residual_model.py', ['--compressible-extension', str(a.extension)], 660),
    ]
    try:
        for name, script, options, timeout in stages:
            report['phase'] = name
            save()
            output = a.output/name
            command = [sys.executable, str(HERE/script), '--output', str(output), *options]
            with (a.output/(name+'.log')).open('x') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                    timeout=timeout, check=True, pass_fds=descriptors)
            path = output/('qualified-screen.json' if name == 'model' else 'result.json')
            result = read(path)
            if not result['passed'] or name == 'component' and 2 not in result['eligible_devices']:
                raise ValueError('Original gate failed: '+name)
            report[name+'_passed'] = True
            save()
        report.update(passed=True, phase='model_screen_passed_needs_observed_bracket',
            scope='Unchanged original synthetic/actual/native FP64, all100adapter-gradient/norm and seven-update materiality/drift gates. No600 or heldout qualification.')
        save()
    except BaseException as error:
        report.update(error=repr(error))
        save()
        raise
