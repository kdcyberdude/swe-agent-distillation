"""Fresh-prefix FP64 attention reference for captured native QAT BF16 tensors."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from inference_adk_qat_numeric import error_metrics


def reference(q, k, v, rows, metadata):
    heads, kv_heads, width = (metadata[key] for key in ('num_heads', 'num_kv_heads', 'head_size'))
    if (any(value.dtype != torch.bfloat16 or value.ndim != 2 for value in (q, k, v))
            or q.shape != (len(k), heads * width) or k.shape != v.shape
            or k.shape[1] != kv_heads * width or heads % kv_heads):
        raise ValueError('Require matching actual BF16 fresh-prefix GQA tensors')
    if any(not torch.isfinite(value).all() for value in (q, k, v)):
        raise ValueError('Nonfinite represented attention input')
    left, right = metadata['sliding_window']
    if left < -1 or right not in (-1, 0):
        raise ValueError('Require original causal local/global window')
    query = q[rows].double().reshape(len(rows), kv_heads, heads // kv_heads, width).permute(1, 2, 0, 3)
    key = k.double().reshape(len(k), kv_heads, width).permute(1, 0, 2)[:, None]
    value = v.double().reshape(len(v), kv_heads, width).permute(1, 0, 2)[:, None]
    scores = (query @ key.transpose(-2, -1)) * metadata['scale']
    cap = metadata['logits_soft_cap']
    if cap:
        scores = torch.tanh(scores / cap) * cap
    positions = torch.arange(len(k), device=q.device)
    mask = positions[None, :] <= rows[:, None]
    if left >= 0:
        mask &= positions[None, :] >= rows[:, None] - left
    result = scores.masked_fill(~mask, float('-inf')).softmax(-1) @ value
    return result.permute(2, 0, 1, 3).reshape(len(rows), heads * width)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def audit(directory, output):
    manifest = json.loads((directory / 'manifest.json').read_text())
    path = directory / 'projection_inputs.safetensors'
    if sha(path) != manifest['tensor_file_sha256'] or not manifest['eager_capture']:
        raise ValueError('Original represented capture changed')
    tensors = load_file(path, device='cpu')
    output.mkdir(parents=True, exist_ok=False)
    reports, references = [], {}
    for name, metadata in manifest['attention'].items():
        values = [tensors[name + '.' + part] for part in ('q', 'k', 'v', 'output')]
        for part, value in zip(('q', 'k', 'v', 'output'), values, strict=True):
            expected = manifest['tensors'][name + '.' + part]
            digest = hashlib.sha256(value.view(torch.uint8).numpy().tobytes()).hexdigest()
            if list(value.shape) != expected['shape'] or digest != expected['sha256']:
                raise ValueError('Captured tensor differs from original manifest')
        tokens = metadata.get('capture_tokens_requested', 8192)
        if (not 8192 <= tokens < 32768 or any(value.shape[0] != tokens for value in values)
                or ('capture_tokens_requested' in metadata and tokens != manifest['input_tokens'])):
            raise ValueError('Require the complete declared original fresh prefix')
        rows = torch.linspace(0, tokens - 1, 64).long()
        exact = reference(*values[:3], rows, metadata)
        actual = values[3][rows]
        metrics = error_metrics(exact, actual)
        difference = (actual.double() - exact).abs()
        top = difference.flatten().topk(16)
        outliers = [dict(row=int(rows[int(index) // exact.shape[1]]),
            column=int(index) % exact.shape[1], absolute_error=float(error),
            reference=float(exact.flatten()[index]), native=float(actual.flatten()[index]))
            for error, index in zip(top.values, top.indices, strict=True)]
        passed = (metrics['normalized_RMS_error'] <= .0078125
            and metrics['max_absolute_error_over_reference_RMS'] <= .0625)
        reports.append(dict(name=name, metadata=metadata, **metrics, largest_errors=outliers,
            passed=passed, rows=rows.tolist()))
        references[name + '.rows'] = rows
        references[name + '.FP64'] = exact
    if len(reports) != 2:
        raise ValueError('Require both original local/global attention captures')
    save_file(references, output / 'attention_FP64.safetensors')
    result = dict(passed=all(row['passed'] for row in reports), cases=reports,
        original_capture_manifest_sha256=sha(directory / 'manifest.json'),
        original_capture_tensor_sha256=sha(path), FP64_file_sha256=sha(output / 'attention_FP64.safetensors'),
        reference_source_sha256=sha(Path(__file__)), torch_version=torch.__version__,
        GPU_kernels_executed=False, model_quality_qualified=False,
        scope='CPU FP64 reference of the same represented BF16 Q/K/V after native norm/RoPE. '
              'Exactly original scale, causal mask, window and softcap;64 evenly spaced queries, '
              'all declared original key/value positions and every output column. Inference forward '
              'only. Two BF16 unit-roundoffs normalized RMS and16 for largest error, fixed prospectively. '
              'This controls operation accuracy, not model quality, repeatability or performance.')
    (output / 'audit.json').write_text(json.dumps(result, indent=2) + '\n')
    if not result['passed']:
        raise RuntimeError('Original native attention fails the prospective FP64 limits')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, args.output)))
