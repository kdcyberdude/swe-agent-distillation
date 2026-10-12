"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-parent-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='6b63302cadae40f5b627cd0a932f8ebb4384491015a25c46deab73c6d0503157':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v2.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    if _name=='authority':_old=_old.replace('180','240')
    _pairs2=(("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v2.py'"),("PREFIX+'assembly-v1.py'","PREFIX+'assembly-v2.py'"),
        ("PREFIX+'worker-v1.py'","PREFIX+'worker-v2.py'"),("PREFIX+"+chr(34)+"worker-v1.py'"+chr(34),"PREFIX+"+chr(34)+"worker-v2.py'"+chr(34)))
    _new=_old
    for _a,_b in _pairs2:_new=_new.replace(_a,_b)
    _inverse2=_new
    for _a,_b in reversed(_pairs2):_inverse2=_inverse2.replace(_b,_a)
    require(_inverse2==_old,'Whole original provider/authority inverse except v2 file routes')
    exec(compile(_new,str(_physical)+':v2_'+_name,'exec'),globals())

if __name__=='__main__':main()
