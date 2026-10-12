"""Original v2 actor/model build, plus independently reviewed v3 parent sources."""
import ast
import hashlib
import json
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('baseline32k-vllm-batch-helper-v2.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='4ebf748f119a85689ef29bf6cdce41ed8ea649a056e26d91048b22c7369d3d96':
    raise ValueError('Frozen original v2 model/source builder')
_tree=ast.parse(_raw)
_tree.body.pop()
exec(compile(_tree,str(_physical),'exec'),globals())
_v2_build=build_current_manifest
V3_PARENT_PREP=HERE/'baseline32k-vllm-batch-parent-preparation-v3.json'
V3_DISPATCH_PREP=HERE/'baseline32k-vllm-batch-dispatch-preparation-v3.json'


def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    manifest=_v2_build(startup_ref,runtime_ref,manifest_id,port,output)
    source={}
    for path in (V3_PARENT_PREP,V3_DISPATCH_PREP):
        raw,value=pinned(path)
        prep=json.loads(raw)
        require(prep['source_proof_passed'] is True and prep['dispatch_ready'] is False,
            'Source-qualified v3 parent preparations remain separate from actor authority')
        for name,digest in prep['source_sha256'].items():
            require(name not in source or source[name]==digest,'Consistent reviewed v3 source union')
            source[name]=digest
        source[str(path.relative_to(ROOT))]=value['sha256']
    # The exact v2 union function proves all fields outside source_sha256 unchanged.
    return current().current_source_union(manifest,source)


if __name__=='__main__':
    main()
