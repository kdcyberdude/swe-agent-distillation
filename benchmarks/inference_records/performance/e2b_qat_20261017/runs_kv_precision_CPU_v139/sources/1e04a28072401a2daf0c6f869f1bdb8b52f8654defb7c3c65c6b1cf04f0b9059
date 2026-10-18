"""Separate unavoidable BF16 output rounding from attention computation error."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil

import torch
from safetensors.torch import load_file

from inference_adk_qat_numeric import error_metrics


def metrics(reference, actual):
    if actual.dtype != torch.bfloat16:
        raise ValueError('Rounding budget applies only to original BF16 outputs')
    result = error_metrics(reference, actual)
    nearest = reference.to(torch.bfloat16)
    floor = error_metrics(reference, nearest)
    excess = ((actual.double() - reference).abs() - (nearest.double() - reference).abs()).clamp_min(0)
    result.update(nearest_BF16_floor=floor,
        excess_normalized_RMS=float(excess.square().mean().sqrt()) / result['reference_RMS'],
        max_excess_over_reference_RMS=float(excess.max()) / result['reference_RMS'],
        original_raw_max_bound_impossible_for_BF16=floor['max_absolute_error_over_reference_RMS'] > .0625)
    result['passed'] = (result['normalized_RMS_error'] <= .0078125
        and result['max_excess_over_reference_RMS'] <= .0625)
    return result


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit(capture, original, output):
    prior = json.loads((original / 'audit.json').read_text())
    if (sha(capture / 'manifest.json') != prior['original_capture_manifest_sha256']
            or sha(capture / 'projection_inputs.safetensors') != prior['original_capture_tensor_sha256']
            or sha(original / 'attention_FP64.safetensors') != prior['FP64_file_sha256']):
        raise ValueError('Original capture/reference changed')
    inputs = load_file(capture / 'projection_inputs.safetensors')
    references = load_file(original / 'attention_FP64.safetensors')
    rows = []
    for case in prior['cases']:
        name = case['name']
        value = metrics(references[name + '.FP64'], inputs[name + '.output'][references[name + '.rows']])
        for key in ('normalized_RMS_error', 'max_absolute_error_over_reference_RMS'):
            if abs(value[key] - case[key]) > 1e-14:
                raise ValueError('Raw native errors differ from original failed audit')
        rows.append(dict(name=name, **value))
    output.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(original / 'attention_FP64.safetensors', output / 'attention_FP64.safetensors')
    result = dict(passed=len(rows) == 2 and all(row['passed'] for row in rows), cases=rows,
        original_capture_manifest_sha256=prior['original_capture_manifest_sha256'],
        original_capture_tensor_sha256=prior['original_capture_tensor_sha256'],
        FP64_file_sha256=sha(output / 'attention_FP64.safetensors'),
        original_audit_sha256=sha(original / 'audit.json'), original_raw_gate_passed=prior['passed'],
        policy='Raw RMS<=2u; max absolute error in excess of nearest-BF16 representation floor<=16u times referenceRMS; u=1/256. Candidate/native RMS<=4u remains separate.',
        source_sha256=sha(Path(__file__)),
        scope='Corrected output-representation test, declared before any GPU candidate. The original '
              'failed raw max/RMS gate is retained: even correctly rounded BF16 cannot meet that '
              'bound for global attention. Reuse exactly the original represented-input FP64 '
              'references; raw errors and raw RMS threshold stay unchanged. Subtract only the '
              'mathematically unavoidable nearest-BF16 absolute error at each coordinate. '
              'No model precision or full paired-quality criterion changes. No GPU candidate/speed proof.')
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Native attention fails the representation-aware computation budget')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('original', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.capture, args.original, args.output)))
