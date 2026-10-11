"""Default-off M2 successor: bind private helpers before inherited site imports."""
import ast
import hashlib
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-original-K6-native-M2-actor-prep-resume-20261011-assembly-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=6155 or hashlib.sha256(_raw).hexdigest()!='4f40e4f982c560a99aafc1ae20778080db5c7b66ee92e8d407efbe3af6616c92':raise ValueError('Frozen M2 import-order failure control')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact old final entry')
exec(compile(_tree,str(_physical),'exec'),globals())
PREFIX='grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
PREPARATION=HERE/(PREFIX+'preparation-v1.json');WORKER=HERE/(PREFIX+'worker-v1.py');SITE=HERE/(PREFIX+'site-v1.py')

def private_activate():
    # Helpers were installed once after the guarded start_site admission.
    _native_activation()

def start_site(path):
    _, d = manifest_gate(Path(path), runtime=True)
    runtime().install_native_helpers(_view())
    tree, original, _ = site_tree(d)
    exec(compile(tree, str(original), 'exec'), dict(__file__=str(original),
         __name__='_private_actor_startup_site', diagnostic=d, _private_activate=private_activate))

if __name__=='__main__':main()
