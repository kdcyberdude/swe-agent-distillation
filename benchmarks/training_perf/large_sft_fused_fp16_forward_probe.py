"""Unchanged v3 numerical gates and memory measurements for FP16 forward."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'large_sft_joined_pack_probe.py'
spec = importlib.util.spec_from_file_location('fp16_forward_probe_parent', PARENT)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
probe = parent.probe
probe.PROVIDER = HERE / 'large_sft_fused_fp16_forward_attention.py'
original_identities = parent.source_identities


def source_identities():
    identities = original_identities()
    for path in (Path(__file__), PARENT, probe.PROVIDER,
                 HERE / 'large_sft_joined_pack_attention.py',
                 HERE / 'test_large_sft_fused_fp16_forward_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = (
        'FP16 fused forward after BF16 QKV conversion, BF16 returned Y; '
        'unchanged joined_pack dual-BF16/FP32 VJP; exponent rounding is not exact')
    return identities


parent.source_identities = probe.source_identities = source_identities

if __name__ == '__main__':
    parent.admit_long()
    probe.main()
