"""Reuse the bounded batched probe for the fused-forward/native-VJP successor."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "large_sft_batched_probe.py"
spec = importlib.util.spec_from_file_location("hybrid_bounded_base_probe", BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.PROVIDER = HERE / "large_sft_hybrid_attention.py"
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, HERE / "large_sft_hybrid_attention.py",
                 HERE / "large_sft_batched_attention.py", HERE / "large_sft_attention.py"):
        identities["files"][str(path)] = probe.numeric.sha(path)
    identities["candidate_arithmetic"] = "Fused local/global forward plus batched dual-BF16 FP32-accumulating ideal-attention VJP; independently recomputed; not rounded-forward derivative"
    return identities


probe.source_identities = source_identities

if __name__ == "__main__":
    probe.main()
