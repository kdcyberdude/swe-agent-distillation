"""Default-off same frozen v2 control; v3 provider routes only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve();_prior=_physical.with_name('baseline32k-vllm-head-gap-assembly-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='cc41aa7b86aff97ce571c60d0e7adcf21eb6cc99583c6af2b4d3f37cf1e5ad8b':raise ValueError('Frozen v2 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/(PREFIX+'preparation-v3.json');WORKER=HERE/(PREFIX+'worker-v3.py');SITE=HERE/(PREFIX+'site-v3.py')
_route3=_runtime_route_old.replace("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v3.py'")
require(_route3.replace("PREFIX+'runtime-v3.py'","PREFIX+'runtime-v1.py'")==_runtime_route_old,'Whole original runtime provider inverse')
exec(compile(_route3,str(_physical)+':actual_callback_v3_runtime','exec'),globals())

if __name__=='__main__':main()
