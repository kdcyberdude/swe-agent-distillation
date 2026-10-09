"""Run the sealed five-counter SFT controller with E2B-only admission.

Only the model admission and printed scope change. The existing generic rank
boundary adapter, collector, lease checks and resource checks remain unchanged.
Without --run this prints a CPU-only preparation plan and launches no workers.
"""
import hashlib
from pathlib import Path


BASE = Path(__file__).resolve().parent / "pm_sft_pcie_controller_v1.py"
BASE_SHA256 = "9976f0b448ae23036373cfe9dbacd1d6f136f515333cd42bdc9b9d724ef792dc"


def controller_source():
    raw = BASE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BASE_SHA256:
        raise ValueError("Sealed PM controller source changed")
    source = raw.decode()
    replacements = {
        'arguments[arguments.index("--model") + 1] != "31b"':
            'arguments[arguments.index("--model") + 1] != "e2b"',
        "Pin the current31B worker and let this controller set its fresh output":
            "Pin the current E2B worker and let this controller set its fresh output",
        "synchronized six-rank measured31B update":
            "synchronized six-rank measured E2B update",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise ValueError("Sealed E2B controller substitution changed")
        source = source.replace(before, after)
    return source


if __name__ == "__main__":
    exec(compile(controller_source(), str(BASE), "exec"), globals())
