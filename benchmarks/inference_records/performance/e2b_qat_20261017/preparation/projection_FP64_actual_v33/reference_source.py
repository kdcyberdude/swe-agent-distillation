"""Freeze actual-input FP64 projection references for original group32 QAT weights."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from inference_adk_qat_capture import CHECKPOINT_SHA256, CONFIG_SHA256, TARGETS
from inference_adk_qat_numeric import unpack_w4a16


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def fingerprint(value):
    return hashlib.sha256(value.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def build(model, capture, output):
    manifest = json.loads((capture / 'manifest.json').read_text())
    if (sha(model / 'config.json') != CONFIG_SHA256
            or sha(model / 'model.safetensors') != CHECKPOINT_SHA256
            or sha(capture / 'projection_inputs.safetensors') != manifest['tensor_file_sha256']):
        raise ValueError('Original checkpoint or represented inputs changed')
    inputs = load_file(capture / 'projection_inputs.safetensors', device='cpu')
    output.mkdir(parents=True, exist_ok=False)
    references, records = {}, []
    with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as file:
        for name in TARGETS:
            x = inputs[name]
            if (x.dtype != torch.bfloat16 or x.shape[0] != 8192 or not torch.isfinite(x).all()
                    or fingerprint(x) != manifest['tensors'][name]['sha256']):
                raise ValueError('Require original8192-row BF16 projection input')
            prefix, part = name.rsplit('.', 1)
            parts = {'qkv_proj': ('q', 'k', 'v'), 'gate_up_proj': ('gate', 'up'),
                     'down_proj': ('down',)}[part]
            names = [f'model.language_model.{prefix}.{p}_proj' for p in parts]
            packed = torch.cat([file.get_tensor(p + '.weight_packed') for p in names])
            scales = torch.cat([file.get_tensor(p + '.weight_scale') for p in names])
            weight = unpack_w4a16(packed, scales)
            if weight.shape[1] != x.shape[1] or not torch.isfinite(weight).all():
                raise ValueError('Original weight/input dimensions or finite contract differ')
            cases = []
            for count in (128, 8192):
                rows = torch.linspace(0, count - 1, 64).long()
                actual = x[rows].double()
                exact = actual @ weight.t()
                checks = []
                for row, column in ((0, 0), (0, weight.shape[0] - 1),
                                    (63, 0), (63, weight.shape[0] - 1)):
                    products = [a * b for a, b in zip(actual[row].tolist(), weight[column].tolist(), strict=True)]
                    scalar = math.fsum(products)
                    bound = 8 * math.ulp(1.) * len(products) * math.fsum(abs(v) for v in products)
                    error = abs(float(exact[row, column]) - scalar)
                    if error > bound:
                        raise ValueError('Independent FP64 scalar dot/reference disagreement')
                    checks.append(dict(row=int(rows[row]), column=column, error=error, FP64_bound=bound))
                key = name + f'.M{count}'
                references[key + '.rows'], references[key + '.FP64'] = rows, exact
                cases.append(dict(rows=count, sampled_rows=rows.tolist(), shape=list(exact.shape),
                    reference_sha256=fingerprint(exact), independent_scalar_checks=checks))
            records.append(dict(name=name, checkpoint_matrices=names, weight_shape=list(weight.shape),
                input_sha256=fingerprint(x), packed_sha256=fingerprint(packed), scales_sha256=fingerprint(scales), cases=cases))
            del weight, packed, scales
    save_file(references, output / 'projection_FP64.safetensors')
    result = dict(completed=True, matrices=records, cases=12,
        original_capture_manifest_sha256=sha(capture / 'manifest.json'),
        checkpoint_sha256=CHECKPOINT_SHA256, config_sha256=CONFIG_SHA256,
        FP64_file_sha256=sha(output / 'projection_FP64.safetensors'), source_sha256=sha(Path(__file__)),
        GPU_kernels_executed=False, candidate_evaluated=False,
        scope='CPU FP64 dot products of original represented BF16 activations and original '
              'signed int4 times represented BF16 group32 scales; no rounded BF16 weight reference. '
              'Six original fused QKV/MLP projections, M128 and8192,64 evenly spaced actual rows '
              'and every output column. Independent math.fsum scalar checks use a prospective '
              '8*epsilon64*K*sum(abs(products)) bound. No model quality or speed qualification.')
    (output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', type=Path)
    parser.add_argument('capture', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(build(args.model, args.capture, args.output)))
