"""Bind replay identity/model evidence before the original qualified eight worker."""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "grpo_workstation_lab/orchestration"),
               str(ROOT / "grpo_workstation_lab/adapters")]

if __name__ == "__main__":
    manifest = Path(sys.argv[sys.argv.index("--runtime-manifest") + 1])
    identity = json.loads(manifest.read_text())["id"]
    if not re.fullmatch(r"RESUMNATIVEK6UPDATEGPUSETUP[A-Z0-9]+", identity) or manifest.parent.name != identity:
        raise ValueError("Only a fresh GPUSETUP diagnostic manifest is accepted")
    import PP1_three_actor_K6_gate_v1 as model_gate
    import boot_evidence
    boot_evidence.bind(model_gate)
    import native_CURRENT_eight_async_gate_v1 as gate
    gate.IDENT = identity
    gate.before_torch()
    import native_CURRENT_eight_async_update_v1 as worker
    worker.main()
