"""Default-off private successor: bind the original compiled actor file identity."""
import ast
import hashlib
from pathlib import Path

_physical = Path(__file__).resolve()
_prior = _physical.with_name('grpo31-private-actor-megakernel-startup-resume-20261011-assembly-v1.py')
_prior_sha = '3d84f18e09a4f18caa42690e17a20e82e9383fe65782ebed9c2343a3ae85f513'
if _prior.stat().st_size != 15882:
    raise ValueError('Exact frozen startup assembly size')
_original = _prior.read_bytes().decode()
if hashlib.sha256(_original.encode()).hexdigest() != _prior_sha:
    raise ValueError('Exact frozen startup assembly SHA')
_seams = [
    ("PREFIX = 'grpo31-private-actor-megakernel-startup-resume-20261011-'",
     "PREFIX = 'grpo31-private-startup-entry-recovery-resume-20261011-'"),
    ("namespace = dict(Path=Path, os=os, __name__='_private_actor_worker', d=private_d, SITE=private_site)",
     "namespace = dict(Path=Path, os=os, __name__='_private_actor_worker', __file__=str(ACTOR), d=private_d, SITE=private_site)"),
    ("    namespace['worker'](path)",
     "    require(namespace['worker'].__globals__['__file__'] == str(ACTOR)\n"
     "            and namespace['worker'].__code__.co_filename == str(ACTOR) + ':private_startup',\n"
     "            'Exact original compiled actor file identity')\n"
     "    namespace['worker'](path)"),
]
_compiled = _original
for _before, _after in _seams:
    if _compiled.count(_before) != 1:
        raise ValueError('One declared startup entry seam')
    _compiled = _compiled.replace(_before, _after)
_inverse = _compiled
for _before, _after in reversed(_seams):
    _inverse = _inverse.replace(_after, _before)
if _inverse != _original:
    raise ValueError('Whole startup assembly inverse')
_tree = ast.parse(_compiled)
_entry = _tree.body.pop()
if not (isinstance(_entry, ast.If) and ast.unparse(_entry.test) == "__name__ == '__main__'"):
    raise ValueError('Exact original assembly entry')
exec(compile(_tree, str(_physical), 'exec'), globals())
if __name__ == '__main__':
    main()
