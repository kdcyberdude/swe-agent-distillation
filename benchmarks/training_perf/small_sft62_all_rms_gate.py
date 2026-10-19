"""Admit one all-device RMS model bracket only after actual two-class FP64 gates."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--extension',type=Path,required=True)
    p.add_argument('--CPU-job',type=Path,required=True)
    p.add_argument('--fast-job',type=Path,required=True)
    p.add_argument('--source-proof',type=Path,required=True)
    a = p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if read(a.CPU_job/'receipt.json').get('exit_code') != 0 or not read(a.CPU_job/'worker/result.json')['passed']:
        raise ValueError('Actual all-device CPU placement proof required before CUDA')
    cpu_pins = read(a.CPU_job/'job.json')['source_sha256']
    # The inherited queue manifest also pinned unrelated attention diagnostics.
    # Verify the sources actually exercised by the RMS CPU suite; the GPU job
    # independently pins its complete current execution dependencies.
    cpu_sources = ('small_sft62_all_rms_binding.py','small_sft62_all_rms_model.py',
        'small_sft62_all_rms_bracket.py','test_small_sft62_all_rms.py',
        'small_sft_residual_rms_binding.py',
        'small_sft_residual_rms_model_run.py','small_sft_residual_rms_model_probe.py',
        'test_small_sft_residual_rms_binding.py','test_small_sft_residual_rms_capture.py')
    for filename in cpu_sources:
        name = str(HERE/filename)
        expected = cpu_pins[name]
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != expected:
            raise ValueError('CPU-proved placement source changed: '+name)
    if read(a.fast_job/'receipt.json').get('exit_code') != 0:
        raise ValueError('Actual fresh fast-device numerical job must complete')
    numerical_pins = read(a.fast_job/'job.json')['source_sha256']
    for filename in ('small_sft_residual_rms.py','small_sft_rmsnorm.py'):
        name = str(HERE/filename)
        if hashlib.sha256(Path(name).read_bytes()).hexdigest() != numerical_pins[name]:
            raise ValueError('Actual numerical-proof kernel source changed: '+name)
    proofs = [read(a.fast_job/'worker/fast_RMS/result.json'),read(a.source_proof)]
    for proof,device in zip(proofs,(0,2)):
        if not proof['passed'] or proof['device'] != device or len(proof['cases']) != 5:
            raise ValueError('Actual five-role RMS proof required on both GPU classes')
        for case in proof['cases']:
            for metric in case['FP64']:
                limits = (.01,.10) if metric['name'] == 'Y' else (.02,.20)
                if (metric['relative_L2'] > limits[0]
                        or metric['max_error_over_reference_peak'] > limits[1]):
                    raise ValueError('Original represented-input FP64 limits failed')
    sys.path.insert(0,str(HERE/'research'))
    from gpu_queue import UUIDS
    import pm_sft_pcie_controller_v1 as leases
    descriptors = tuple(leases.inherited_leases(leases.LAB,list(UUIDS)).values())
    with (a.output/'bracket.log').open('x') as log:
        subprocess.run([sys.executable,str(HERE/'small_sft62_all_rms_bracket.py'),
            '--output',str(a.output/'model'),'--compressible-extension',str(a.extension)],
            stdout=log,stderr=subprocess.STDOUT,timeout=650,check=True,pass_fds=descriptors)
    result = read(a.output/'model/result.json')
    times = {row['name']:row['mean_update_seconds'] for row in result['cohorts']}
    drift = abs(times['before']-times['after']) if 'after' in times else None
    savings = min(t for name,t in times.items() if name != 'candidate')-times['candidate']
    performance = drift is not None and savings > max(.037289,drift) and times['candidate'] < 3.7165886084630055
    (a.output/'result.json').write_text(json.dumps(dict(passed=True,
        performance_gate_passed=performance,original_combined_eligibility=result['eligible'],
        original_five_percent_trajectory_screen=[row['original_five_percent_trajectory_screen'] for row in result['comparisons']],
        mean_update_seconds=times,conservative_saving_seconds=savings,control_drift_seconds=drift,
        actual_two_class_RMS_FP64_passed=True,
        scope='One full seven-update before/all-six-RMS/after screen. Original arithmetic, objective, resource caps,5% experimental trajectory guard and no-model-binary policy retained. Performance gate is separate from numerical and held-out quality qualification; no600/milestone promotion.'),indent=2)+'\n')
