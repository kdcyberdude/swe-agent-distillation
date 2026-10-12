"""Refresh replay-only checkpoint evidence before the unchanged worker entry."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/orchestration"),
               str(ROOT / "grpo_workstation_lab/adapters")]
import PP1_three_actor_K6_gate_v1 as gate
import boot_evidence

if __name__ == "__main__":
    mode = sys.argv.pop(1)
    boot_evidence.bind(gate)
    if mode == "current":
        import native_CURRENT_shared_MLP_stream_update_v2 as worker
    elif mode == "training":
        import train as worker
    else:
        raise ValueError("Expected current or training replay")
    worker.main()
