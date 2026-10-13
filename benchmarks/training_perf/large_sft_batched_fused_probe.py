"""Bounded sibling probe restoring native separate-rounding dS pack fusion.

Fusion preserves separate FP32 subtraction/multiplication and BF16 high/residual
math by source construction. Actual CUDA numerical comparison remains required.
"""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_batched_probe.py'
spec = importlib.util.spec_from_file_location('batched_fused_bounded_base_probe', BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.PROVIDER = HERE / 'large_sft_batched_fused_attention.py'
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER,
                 HERE / 'large_sft_batched_attention.py',
                 HERE / 'test_large_sft_batched_fused_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Batched dual-BF16 contractions with restored native separate-rounding FP32 dS/high/residual pointwise fusion. Same masks/GQA/ordered KV carry; CUDA comparison required; no short-to-training speed prediction.'
    return identities


probe.source_identities = source_identities

if __name__ == '__main__':
    probe.main()
