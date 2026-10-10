"""Default-off local cohort; reuses the frozen executable BF16 arithmetic."""
import hashlib
import importlib.util
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "sft31-current-attention-BF16-resume-20261010-candidate-v3.py"
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != "4143516e1ed031f5090d1306471f69f8a6be35300bec8636dfcb697712878de0":
    raise ValueError("Frozen global BF16 arithmetic pin")
spec = importlib.util.spec_from_file_location("owned_frozen_BF16_arithmetic", SOURCE)
implementation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(implementation)

def create(resident, *, enabled=False):
    return implementation.create(resident, enabled=enabled)
