"""Reuse unchanged v3 short/long gates for the global query512 fast sibling."""
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = HERE / "large_sft_batched_probe.py"
spec = importlib.util.spec_from_file_location("fast512_bounded_base_probe", BASE)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)
probe.PROVIDER = HERE / "large_sft_fast512_attention.py"
_original_identities = probe.source_identities


def source_identities():
    identities = _original_identities()
    for path in (Path(__file__), BASE, probe.PROVIDER,
                 HERE / "large_sft_fast_attention.py", HERE / "large_sft_single_attention.py",
                 HERE / "large_sft_batched_attention.py", HERE / "large_sft_attention.py"):
        identities["files"][str(path)] = probe.numeric.sha(path)
    identities["candidate_arithmetic"] = "Unchanged fused local/global forward; single BF16 independently recomputed VJP; global query512/KV batch1, local query1024/KV batch4; grouping changes require fresh qualification"
    return identities


probe.source_identities = source_identities

if __name__ == "__main__":
    probe.main()
