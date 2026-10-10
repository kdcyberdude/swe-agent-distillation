"""Source-only, byte-invertible removal of the nested MLP checkpoint."""
import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
ORIGINAL = ROOT / "grpo_workstation_lab/adapters/qat_recomputed_mlp_policy_v1.py"
ORIGINAL_SHA = "441993369d1cc7748c9f1c290bdaeff39c9fe827dd8fb4ec726c73ca942a891b"
BEFORE = ('            if torch.is_grad_enabled() and part.requires_grad:\n'
          '                value = checkpoint(self._original_forward, self, part,\n'
          '                    use_reentrant=False, preserve_rng_state=False)\n'
          '            else:\n'
          '                value = self._original_forward(self, part)')
AFTER = '            value = self._original_forward(self, part)'


def require(value, message):
    if not value:
        raise ValueError(message)


def candidate_source(source):
    require(hashlib.sha256(source.encode()).hexdigest() == ORIGINAL_SHA,
            "Exact frozen RecomputedMLP source")
    require(source.count(BEFORE) == 1, "One original nested MLP checkpoint branch")
    changed = source.replace(BEFORE, AFTER, 1)
    require(changed.count(AFTER) == 1 and changed.replace(AFTER, BEFORE, 1) == source,
            "Entire module inverse; only nested MLP checkpoint removed")
    ast.parse(changed)
    return changed


def forward_source(source):
    changed = candidate_source(source)
    cls = next(node for node in ast.parse(changed).body
               if isinstance(node, ast.ClassDef) and node.name == "RecomputedMLP")
    return ast.get_source_segment(changed, next(node for node in cls.body
               if isinstance(node, ast.FunctionDef) and node.name == "forward"))
