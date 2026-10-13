"""Reuse unchanged v3 gates/memory records for FP16 forward with query256 VJP."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'large_sft_joined_pack_probe.py'
spec = importlib.util.spec_from_file_location('fp16_forward256_probe_parent', PARENT)
parent = importlib.util.module_from_spec(spec); spec.loader.exec_module(parent)
probe = parent.probe
probe.PROVIDER = HERE / 'large_sft_fused_fp16_forward256_attention.py'
original_identities = parent.source_identities


def source_identities():
    identities = original_identities()
    for path in (Path(__file__), PARENT, probe.PROVIDER,
                 HERE / 'large_sft_fused_fp16_forward_attention.py',
                 HERE / 'large_sft_joined_pack256_attention.py', HERE / 'large_sft_joined_pack_attention.py',
                 HERE / 'test_large_sft_fused_fp16_forward256_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Frozen FP16 fused-forward body on represented BF16 inputs and BF16 returned Y; precise joined dual-BF16/fused P pack VJP global query256/KVbatch1, local query1024/KVbatch4; grouping/exponent changes need fresh qualification'
    return identities


parent.source_identities = probe.source_identities = source_identities

if __name__ == '__main__':
    parent.admit_long()
    probe.main()
