"""Recheck retained sampled GPU outputs against their original FP64 tensors."""
import json
from pathlib import Path
import torch
from safetensors.torch import load_file
from inference_adk_qat_bf16_budget import metrics
from inference_adk_qat_numeric import error_metrics

reports = []
for arch in ('sm120', 'sm89'):
    directory = Path('/' + arch)
    result = json.loads((directory / 'results.json').read_text())
    tensors = load_file(directory / 'sampled_outputs.safetensors')
    if not result['passed'] or len(result['cases']) != 2:
        raise ValueError('Require both complete mixed cases')
    checked = comparisons = 0
    maximum_rms = maximum_excess = 0.
    for case in result['cases']:
        label = case['label']
        exact = tensors[label + '.FP64']
        counts = [count if count <= 5 else 8 for count in case['query_counts']]
        if sum(counts) != len(exact) or not case['full_outputs_finite']:
            raise ValueError('Incomplete sampled contexts or nonfinite full GPU output')
        for mode in ('eager', 'cuda_graph'):
            values = {backend: tensors[label + '.' + mode + '.' + backend]
                      for backend in ('native', 'candidate')}
            start = 0
            for count in counts:
                for value in values.values():
                    measured = metrics(exact[start:start + count], value[start:start + count])
                    if not measured['passed']:
                        raise ValueError('Original per-context FP64 computation budget failed')
                    maximum_rms = max(maximum_rms, measured['normalized_RMS_error'])
                    maximum_excess = max(maximum_excess, measured['max_excess_over_reference_RMS'])
                    checked += 1
                difference = error_metrics(values['native'][start:start + count].double(),
                                          values['candidate'][start:start + count])
                if difference['normalized_RMS_error'] > .015625:
                    raise ValueError('Original candidate/native budget failed')
                comparisons += 1
                start += count
            if not torch.equal(values['native'], values['candidate']):
                raise ValueError('Claimed sampled bit equality did not reproduce')
            if not case['full_output_bit_equality_diagnostic'][mode]:
                raise ValueError('Full GPU output was not bit-identical')
    reports.append(dict(architecture=arch, passed=True, FP64_comparisons=checked,
        candidate_native_comparisons=comparisons, max_normalized_RMS=maximum_rms,
        max_excess_over_reference_RMS=maximum_excess, sampled_bit_identical=True,
        full_output_bit_equality_observed_by_GPU=True))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True, reports=reports, GPU_initialized=False)))
