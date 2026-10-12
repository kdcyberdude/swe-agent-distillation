"""Default-off same frozen v2 control; v3 provider routes only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve();_prior=_physical.with_name('baseline32k-vllm-head-gap-parent-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='0d610c38fe074f34758174728644c2b7041365cdf814aa1a6695b166c8428371':raise ValueError('Frozen v2 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v3.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    if _name=='authority':_old=_old.replace('180','240')
    _pairs3=(("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v3.py'"),("PREFIX+'assembly-v1.py'","PREFIX+'assembly-v3.py'"),
        ("PREFIX+'worker-v1.py'","PREFIX+'worker-v3.py'"),("PREFIX+"+chr(34)+"worker-v1.py'"+chr(34),"PREFIX+"+chr(34)+"worker-v3.py'"+chr(34)))
    _new=_old
    for _a,_b in _pairs3:_new=_new.replace(_a,_b)
    _route_inverse3=_new
    for _a,_b in reversed(_pairs3):_route_inverse3=_route_inverse3.replace(_b,_a)
    require(_route_inverse3==_old,'Whole original authority/provider inverse except v3 routes')
    exec(compile(_new,str(_physical)+':v3_'+_name,'exec'),globals())

if __name__=='__main__':main()
