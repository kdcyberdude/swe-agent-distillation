"""Reuse unchanged v3 gates for precise fused-pack query512 hybrid candidate."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "large_sft_batched_probe.py"
spec = importlib.util.spec_from_file_location("hybrid_fused512_base_probe", BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.PROVIDER = HERE / "large_sft_hybrid_fused512_attention.py"
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER,
                 HERE / "large_sft_hybrid_attention.py", HERE / "large_sft_batched_fused_attention.py",
                 HERE / "large_sft_batched_attention.py", HERE / "large_sft_attention.py",
                 HERE / "test_large_sft_hybrid_fused512_attention.py"):
        identities["files"][str(path)] = probe.numeric.sha(path)
    identities["candidate_arithmetic"] = "Fused local/global forward; precise dual-BF16 high/residual independent VJP; unchanged separate-rounding fused dS pack; global query512/KV batch1 and local query1024/KV batch4; fresh grouping qualification"
    return identities


probe.source_identities = source_identities

if __name__ == "__main__":
    probe.main()
