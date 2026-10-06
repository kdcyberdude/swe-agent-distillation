"""Original bounded parent transaction bound to the separate FP32-work probe."""

from pathlib import Path
import sys
from types import FunctionType

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
import gemma_tiled_kernel_probe_v4 as probe
import gemma_tiled_kernel_launch_v2 as prior

for _name, _value in prior.__dict__.items():
    if not _name.startswith("__") and _name != "probe":
        globals()[_name] = _value

launch = FunctionType(prior.launch.__code__, globals())


if __name__ == "__main__":
    launch()
