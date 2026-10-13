"""Reuse unchanged v3 gates for the precise global query1024 hybrid candidate."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "large_sft_batched_probe.py"
spec = importlib.util.spec_from_file_location("hybrid_fused1024_base_probe", BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.PROVIDER = HERE / "large_sft_hybrid_fused1024_attention.py"
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER,
                 HERE / "large_sft_hybrid_fused512_attention.py", HERE / "large_sft_hybrid_attention.py",
                 HERE / "large_sft_batched_fused_attention.py", HERE / "large_sft_batched_attention.py",
                 HERE / "large_sft_attention.py", HERE / "test_large_sft_hybrid_fused1024_attention.py"):
        identities["files"][str(path)] = probe.numeric.sha(path)
    identities["candidate_arithmetic"] = "Fused forward; precise dual-BF16 high/residual VJP and unchanged separate-rounding fused dS pack; global query1024/KV batch1, local query1024/KV batch4; doubled global workspace bound needs actual peak and new numerical qualification"
    return identities


probe.source_identities = source_identities

if __name__ == "__main__":
    probe.main()
