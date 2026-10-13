"""Reuse v3 retained-input probe for joined dual-BF16 GQA head reductions."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / 'large_sft_batched_probe.py'
spec = importlib.util.spec_from_file_location('joined_bounded_probe', BASE)
probe = importlib.util.module_from_spec(spec); spec.loader.exec_module(probe)
probe.PROVIDER = HERE / 'large_sft_joined_attention.py'
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER, HERE / 'large_sft_batched_fused_attention.py',
                 HERE / 'large_sft_batched_attention.py', HERE / 'test_large_sft_joined_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Fused FW, separate-rounding FP32 dS packing, high+residualBF16 contractions; joinedheadGEMMFP32 reduction changesheadadditionorder; global512batch1/local1024batch4; freshv3CUDAcomparison required'
    return identities


probe.source_identities = source_identities

if __name__ == '__main__':
    probe.main()
