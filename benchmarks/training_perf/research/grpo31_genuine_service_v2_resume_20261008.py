"""Unchanged genuine service recipe; fresh capped numeric observer namespace."""
import ast
import hashlib
from pathlib import Path

PRIOR_SOURCE=Path(__file__).with_name('grpo31_genuine_service_resume_20261008.py')
if hashlib.sha256(PRIOR_SOURCE.read_bytes()).hexdigest()!='5921f612d0b0103d0e07706116560251de500399869e2bb754dd2917925f39e0':
    raise ValueError('Frozen genuine service changed')
_source_tree=ast.parse(PRIOR_SOURCE.read_text())
REPLACEMENTS={'grpo31_genuine_authority_resume_20261008':'grpo31_genuine_authority_v2_resume_20261008',
    'grpo31_genuine_site_resume_20261008':'grpo31_genuine_site_v2_resume_20261008',
    'grpo31_genuine_authority_resume_20261008.py':'grpo31_genuine_authority_v2_resume_20261008.py',
    'grpo31_genuine_service_resume_20261008.py':'grpo31_genuine_service_v2_resume_20261008.py'}
SOURCE_SEAMS={value:0 for value in REPLACEMENTS}
for node in ast.walk(_source_tree):
    if isinstance(node,ast.Constant) and node.value in REPLACEMENTS:
        SOURCE_SEAMS[node.value]+=1;node.value=REPLACEMENTS[node.value]
if any(value!=1 for value in SOURCE_SEAMS.values()):raise ValueError('Exact service source routing differs')
exec(compile(ast.fix_missing_locations(_source_tree),__file__,'exec'),globals())
