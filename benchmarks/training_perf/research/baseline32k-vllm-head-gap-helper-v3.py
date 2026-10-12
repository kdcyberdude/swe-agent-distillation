"""Default-off same frozen v2 control; v3 provider routes only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve();_prior=_physical.with_name('baseline32k-vllm-head-gap-helper-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='f74f31dddcb6424debf663589ac82884470503bdb66c4782fb293f095252a46e':raise ValueError('Frozen v2 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/(PREFIX+'dispatch-preparation-v3.json');ASSEMBLY=HERE/'baseline32k-vllm-head-gap-assembly-v3.py'
ASSEMBLY_SHA='9230ab3155bf031bc526cc13f7c556434fde012dae7b4392c93468a56937c138';PARENT_PREP=HERE/'baseline32k-vllm-head-gap-parent-preparation-v3.json'
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    _,PRIVATE_PREP=pinned(HERE/(PREFIX+'preparation-v3.json'))
    _,_parent_ref=pinned(PARENT_PREP);PARENT_PREP_SHA=_parent_ref['sha256']
    return _same_model_build(startup_ref,runtime_ref,manifest_id,port,output)

if __name__=='__main__':main()
