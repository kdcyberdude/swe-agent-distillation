"""Unchanged v3 operation gates for joined attention with fused P decomposition."""
import argparse
import importlib.util
import hashlib
import inspect
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_batched_probe.py'
spec = importlib.util.spec_from_file_location('joined_pack_bounded_probe', BASE)
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
probe.PROVIDER = HERE / 'large_sft_joined_pack_attention.py'
_original_identities = probe.source_identities

_original_run = inspect.getsource(probe.run)
_rendered_run = _original_run
_MEMORY_SEAMS = (
    ('        torch.cuda.synchronize()\n        begin, end = ',
     '        torch.cuda.synchronize()\n        torch.cuda.reset_peak_memory_stats()\n        allocated_before_bytes = torch.cuda.memory_allocated()\n        begin, end = '),
    ('            peak_reserved_bytes=torch.cuda.max_memory_reserved()))',
     '            allocated_before_bytes=allocated_before_bytes,\n            peak_allocated_bytes=torch.cuda.max_memory_allocated(),\n            peak_reserved_bytes=torch.cuda.max_memory_reserved()))'),
)
for _before, _after in _MEMORY_SEAMS:
    if _rendered_run.count(_before) != 1 or _after in _rendered_run:
        raise ValueError('One exact allocated-memory measurement seam required')
    _rendered_run = _rendered_run.replace(_before, _after, 1)
_inverse_run = _rendered_run
for _before, _after in reversed(_MEMORY_SEAMS):
    _inverse_run = _inverse_run.replace(_after, _before, 1)
if _inverse_run != _original_run:
    raise ValueError('Whole measurement-body inverse failed')
exec(compile(_rendered_run, str(__file__) + ':allocated_memory', 'exec'), probe.__dict__)


def source_identities():
    identities = _original_identities()
    identities['probe_run_rendered_sha256'] = hashlib.sha256(_rendered_run.encode()).hexdigest()
    for path in (Path(__file__), BASE, probe.PROVIDER, HERE / 'large_sft_joined_attention.py',
                 HERE / 'large_sft_batched_fused_attention.py', HERE / 'large_sft_batched_attention.py',
                 HERE / 'test_large_sft_joined_pack_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Unchanged fused forward and joined dual-BF16 VJP; P high/residual decomposition fused with separate FP32 subtract and BF16 rounding; globalquery512/KVbatch1 localquery1024/KVbatch4; fresh CUDA qualification required'
    return identities


def admit_long(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--mode', default='short')
    parser.add_argument('--short-receipt', type=Path)
    args, _ = parser.parse_known_args(argv)
    if args.run and args.mode == 'long':
        if args.short_receipt is None:
            raise ValueError('Promising same-source short receipt required before long GPU work')
        prior = json.loads(args.short_receipt.read_text())
        if prior.get('mode') != 'short' or prior.get('error') or not prior.get('candidate_promising') or prior.get('source_identities') != source_identities():
            raise ValueError('Short qualification failed or source changed; no long GPU admission')


probe.source_identities = source_identities

if __name__ == '__main__':
    admit_long()
    probe.main()
