"""Source identities for captured-input dual-online-forward qualification."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT = HERE / 'large_sft_joined_pack_probe.py'
spec = importlib.util.spec_from_file_location('dual_flash_probe_parent', PARENT)
parent = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parent)
probe = parent.probe
probe.PROVIDER = HERE / 'large_sft_dual_flash_attention.py'
original_identities = parent.source_identities


def source_identities():
    identities = original_identities()
    for path in (Path(__file__), PARENT, probe.PROVIDER,
                 HERE / 'large_sft_dual_flash_forward.py',
                 HERE / 'large_sft_joined_pack256_attention.py',
                 HERE / 'test_large_sft_dual_flash_forward.py',
                 HERE / 'test_large_sft_dual_flash_attention.py'):
        identities['files'][str(path)] = probe.numeric.sha(path)
    identities['candidate_arithmetic'] = 'Dual-BF16 online forward and unchanged joined_pack256 VJP; all prior v3 oracle bounds retained'
    return identities
