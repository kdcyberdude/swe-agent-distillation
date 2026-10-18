"""Read-only diagnostic of exact group32 weight products and BF16 rounding."""
import hashlib
import json
from pathlib import Path
import struct
import sys

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT / 'benchmarks/training_perf'))
from inference_adk_qat_numeric import error_metrics, unpack_w4a16

model, output = Path(sys.argv[1]), Path(sys.argv[2])
audit = json.loads((Path(__file__).parent / 'checkpoint_matrix_shape_audit.json').read_text())
assert hashlib.sha256((model / 'config.json').read_bytes()).hexdigest() == audit['checkpoint_config_sha256']
with (model / 'model.safetensors').open('rb') as stream:
    header = stream.read(struct.unpack('<Q', stream.read(8))[0])
assert hashlib.sha256(header).hexdigest() == audit['safetensors_header_sha256']
selected = {}
for name, shape in audit['matrix_shapes'].items():
    selected.setdefault(tuple(shape), name.removesuffix('.weight_shape'))
records = []
with safe_open(model / 'model.safetensors', framework='pt', device='cpu') as tensors:
    for shape, name in sorted(selected.items()):
        packed, scales = tensors.get_tensor(name + '.weight_packed'), tensors.get_tensor(name + '.weight_scale')
        assert tuple(tensors.get_tensor(name + '.weight_shape').tolist()) == shape
        exact = unpack_w4a16(packed, scales)
        assert tuple(exact.shape) == shape
        rounded = exact.to(torch.bfloat16).to(torch.float64)
        fingerprint = lambda t: hashlib.sha256(t.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
        records.append(dict(matrix=name, shape=shape, elements=exact.numel(),
            packed_sha256=fingerprint(packed), scales_sha256=fingerprint(scales),
            BF16_rounded_weight_error=error_metrics(exact, rounded),
            changed_fraction=(exact != rounded).double().mean().item()))
assert not torch.cuda.is_initialized()
result = dict(checkpoint_config_sha256=audit['checkpoint_config_sha256'],
    safetensors_header_sha256=audit['safetensors_header_sha256'],
    torch_version=torch.__version__, cuda_initialized=False, matrices=records,
    scope='One actual original checkpoint matrix per individual shape. Exact integer times represented BF16 '
          'scale is compared with a BF16-rounded weight. This is neither a native Marlin output comparison '
          'nor a model-quality/performance qualification. Full checkpoint hashes remain required at GPU admission.')
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(dict(matrices=len(records), elements=sum(r['elements'] for r in records),
    max_normalized_weight_rounding_RMS=max(r['BF16_rounded_weight_error']['normalized_RMS_error'] for r in records),
    min_changed_fraction=min(r['changed_fraction'] for r in records),
    max_changed_fraction=max(r['changed_fraction'] for r in records))))
