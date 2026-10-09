"""Original capture runner; only fresh genuine authority import changes."""
import ast
import hashlib
from pathlib import Path

PRIOR_SOURCE=Path(__file__).with_name('grpo31_genuine_capture_resume_20261008.py')
if hashlib.sha256(PRIOR_SOURCE.read_bytes()).hexdigest()!='eee11bd2625fee561312feb2c43764907ab10086c7e4f22d04b50f29ee25a98f':
    raise ValueError('Frozen genuine capture route changed')
_tree=ast.parse(PRIOR_SOURCE.read_text());SEAMS=0
for node in ast.walk(_tree):
    if isinstance(node,ast.Import):
        for alias in node.names:
            if alias.name=='grpo31_genuine_authority_resume_20261008':alias.name='grpo31_genuine_authority_v2_resume_20261008';SEAMS+=1
if SEAMS!=1:raise ValueError('Exact capture authority route differs')
exec(compile(ast.fix_missing_locations(_tree),__file__,'exec'),globals())
