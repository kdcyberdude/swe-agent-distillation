"""Add trace markers at the unchanged fixed-call worker's existing sync points."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/orchestration"),
               str(ROOT / "grpo_workstation_lab/adapters")]
import PP1_three_actor_K6_gate_v1 as gate
import boot_evidence


def main():
    boot_evidence.bind(gate)
    import train
    import torch
    source = Path(train.__file__).resolve()
    expected = "463929defcf3f5fecaa80374ca3958221874e9e95b99f1cc2d7907181f339785"
    if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
        raise ValueError("Trace sync-point map requires the pinned training source")
    phases = {74: "model_loaded", 96: "step_start", 103: "forward_end",
              110: "backward_end", 131: "step_end"}
    original = torch.cuda.synchronize
    marks = []

    def synchronize(*args, **kwargs):
        result = original(*args, **kwargs)
        frame = sys._getframe(1)
        if Path(frame.f_code.co_filename).resolve() == source and frame.f_lineno in phases:
            repetition = frame.f_locals.get("repeat", -1)
            phase = phases[frame.f_lineno]
            label = f"gpu_setup_phase|repetition={repetition}|phase={phase}"
            torch.cuda.nvtx.mark(label)
            marks.append({"repetition": repetition, "phase": phase,
                          "monotonic_ns": time.monotonic_ns(), "source_line": frame.f_lineno})
        return result

    output = Path(sys.argv[sys.argv.index("--output") + 1])
    torch.cuda.synchronize = synchronize
    try:
        train.main()
    finally:
        torch.cuda.synchronize = original
        (output / f"trace-markers-rank{os.environ['LOCAL_RANK']}.json").write_text(
            json.dumps({"training_source_sha256": expected, "marks": marks,
                        "scope": "Markers after existing top-level syncs; no added synchronization"},
                       indent=2) + "\n")


if __name__ == "__main__":
    main()
