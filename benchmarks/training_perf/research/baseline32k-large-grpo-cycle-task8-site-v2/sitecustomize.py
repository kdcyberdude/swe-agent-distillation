"""Original startup/native capture hooks under typed TRAIN epoch authority."""
import ast
import hashlib
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / 'grpo31_genuine_site_v2_resume_20261008/sitecustomize.py'
if hashlib.sha256(SOURCE.read_bytes()).hexdigest() != '3bc82888e06fa58a3866757861c9fd3480de3ff6bd20ac1aaea121179a221816':
    raise ValueError('Frozen original native startup route changed')
tree = ast.parse(SOURCE.read_text())
# V2 itself routes an unchanged startup tree; route its single import source key.
seams = 0
for node in ast.walk(tree):
    if isinstance(node, ast.Constant) and node.value == 'grpo31_genuine_authority_v2_resume_20261008':
        node.value = 'baseline32k-large-grpo-cycle-task8-authority-v2'; seams += 1
if seams != 1: raise ValueError('Exactly one TRAIN startup authority source route required')
exec(compile(ast.fix_missing_locations(tree), __file__, 'exec'), globals())
