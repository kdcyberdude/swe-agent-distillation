"""CPU-only recheck of retained V39 GPU output bytes and FP64 error reports."""
from pathlib import Path
import hashlib
import json
import math

import torch
from safetensors.torch import load_file


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


reference=Path('/reference')
manifest=json.loads((reference/'manifest.json').read_text())
assert sha(reference/'projection_FP64.safetensors')==manifest['FP64_file_sha256']
exact=load_file(reference/'projection_FP64.safetensors')
reports=[]
for arch in ('sm120','sm89'):
    root=Path('/'+arch)
    result=json.loads((root/'results.json').read_text())
    assert sha(root/'sampled_outputs.safetensors')==result['sampled_outputs_sha256']
    values=load_file(root/'sampled_outputs.safetensors')
    original_raw_failures=0
    for case in result['cases']:
        key=case['name']+f'.M{case["rows"]}'
        target=exact[key+'.FP64'];den=target.square().mean().sqrt().item()
        native=values[key+'.marlin'].double()
        for backend in ('marlin','triton','bf16_cache'):
            actual=values[key+'.'+backend]
            assert actual.dtype==torch.bfloat16 and torch.isfinite(actual).all()
            error=(actual.double()-target).abs()
            nearest=(target.to(torch.bfloat16).double()-target).abs()
            rms=error.square().mean().sqrt().item()/den
            maximum=error.max().item()/den
            excess=(error-nearest).clamp_min(0).max().item()/den
            recorded=case['errors'][backend]
            for number,field in ((rms,'normalized_RMS_error'),(maximum,'max_absolute_error_over_reference_RMS'),(excess,'max_excess_over_reference_RMS')):
                assert math.isclose(number,recorded[field],rel_tol=1e-12,abs_tol=1e-14)
            assert bool(rms<=.0078125 and excess<=.0625)==recorded['passed']
            original_raw_failures+=int(maximum>.0625)
            if backend!='marlin':
                difference=(actual.double()-native).square().mean().sqrt().item()/native.square().mean().sqrt().item()
                assert math.isclose(difference,case['candidate_to_native'][backend]['normalized_RMS_error'],rel_tol=1e-12,abs_tol=1e-14)
    reports.append(dict(arch=arch,tensor_sha256=result['sampled_outputs_sha256'],cases=len(result['cases']),
        BF16_tensors=len(values),FP64_comparisons=36,candidate_native_comparisons=24,
        original_raw_max_gate_failures=original_raw_failures))
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,CUDA_initialized=False,architectures=reports,
    FP64_sha256=manifest['FP64_file_sha256']),indent=2))
