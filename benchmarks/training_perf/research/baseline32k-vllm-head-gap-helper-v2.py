"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-head-gap-helper-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='d459a732f64fa03f4183984c13bfec3796416c6305abe540ac6e7e055b7c4dc1':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())

PREPARATION=HERE/(PREFIX+'dispatch-preparation-v2.json')
ASSEMBLY=HERE/'baseline32k-vllm-head-gap-assembly-v2.py'
ASSEMBLY_SHA='cc41aa7b86aff97ce571c60d0e7adcf21eb6cc99583c6af2b4d3f37cf1e5ad8b'
PARENT_PREP=HERE/'baseline32k-vllm-head-gap-parent-preparation-v2.json'
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    _,PRIVATE_PREP=pinned(HERE/(PREFIX+'preparation-v2.json'))
    _,_parent_ref=pinned(PARENT_PREP);PARENT_PREP_SHA=_parent_ref['sha256']
    return _same_model_build(startup_ref,runtime_ref,manifest_id,port,output)

if __name__=='__main__':main()
