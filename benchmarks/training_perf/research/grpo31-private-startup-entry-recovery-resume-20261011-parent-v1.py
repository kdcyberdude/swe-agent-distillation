"""Default-off original owner/lease parent, privately bound to the repaired assembly."""
import ast
import hashlib
from pathlib import Path

_physical = Path(__file__).resolve()
_prior = _physical.with_name('grpo31-private-startup-parent-resume-20261011-parent-v1.py')
if _prior.stat().st_size != 18383:
    raise ValueError('Exact frozen startup parent size')
_original = _prior.read_bytes().decode()
if hashlib.sha256(_original.encode()).hexdigest() != 'e3376105e889515fc91da94d9d8a65cea434eded9d33289ac961ea94f23d9c4e':
    raise ValueError('Exact frozen startup parent SHA')
_seams = [
    ("PREFIX = 'grpo31-private-startup-parent-resume-20261011-'",
     "PREFIX = 'grpo31-private-startup-entry-recovery-resume-20261011-'"),
    ("PREPARATION = HERE / (PREFIX + 'preparation-v1.json')",
     "PREPARATION = HERE / (PREFIX + 'parent-preparation-v1.json')"),
]
_compiled = _original
for _before, _after in _seams:
    if _compiled.count(_before) != 1:
        raise ValueError('One declared parent identity seam')
    _compiled = _compiled.replace(_before, _after)
_inverse = _compiled
for _before, _after in reversed(_seams):
    _inverse = _inverse.replace(_after, _before)
if _inverse != _original:
    raise ValueError('Whole original parent inverse')
_tree = ast.parse(_compiled)
_entry = _tree.body.pop()
if not (isinstance(_entry, ast.If) and ast.unparse(_entry.test) == "__name__ == '__main__'"):
    raise ValueError('Exact original parent entry')
exec(compile(_tree, str(_physical), 'exec'), globals())
_original_authority = authority


def authority():
    module = _original_authority()
    module.ASSEMBLY = HERE / (PREFIX + 'assembly-v1.py')
    module.ASSEMBLY_SHA = 'f3c3674706f0a3bc047bf1fc319652bb409560fe07b3e58630f8292e39bf52b6'
    return module


if __name__ == '__main__':
    main()
