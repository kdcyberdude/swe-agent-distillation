"""Same private parent with a source-pinned, freshly earned admitted boot epoch."""
import ast
import hashlib
import json
from pathlib import Path

_physical=Path(__file__).resolve()
_v2=_physical.with_name('baseline32k-vllm-batch-parent-v2.py')
_raw=_v2.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='f9bde1ba20da9368475786b571f97196e47baea3c7ecd41105cbe1644c342a91':
    raise ValueError('Frozen failed v2 parent control')
_tree=ast.parse(_raw)
_tree.body.pop()
exec(compile(_tree,str(_physical),'exec'),globals())
_native_path=HERE/'baseline32k-vllm-batch-native-currentboot-v2.json'
_native_raw=_native_path.read_bytes()
require(hashlib.sha256(_native_raw).hexdigest()=='7d7abec05b957feac07f236a8045529e35aee6478968b175a1bd70ba7333ca60',
    'Exact genuinely rehashed new-boot native identity receipt')
_native=json.loads(_native_raw)
_DECLARED_BOOT='371b8760-eaea-48a6-a0ac-4da0d21a8297'
require(_native['schema']=='root_native_library_currentboot_identity_v1' and _native['passed'] is True
    and _native['boot_id']==_DECLARED_BOOT and _native['full_hash_passes']==1
    and _native['read_bytes']==_native['stat'][2]==78014032
    and _native['sha256']=='7a283666e16f66348351ed0e877425016b09e1986a2a1086b0aaad08dbadd101',
    'Actual fresh full native identity earns the newly declared source-pinned epoch')
_before="BOOT = '16a0d926-5510-458c-b152-0d03b3cbc079'"
_after="BOOT = '"+_DECLARED_BOOT+"'"
require(_compiled.count(_before)==1,'Exactly one inherited stale epoch declaration')
_old_compiled=_compiled
_compiled=_compiled.replace(_before,_after)
require(_compiled.replace(_after,_before)==_old_compiled,'Entire parent source inverse except admitted epoch')
_assignments=[n for n in ast.parse(_compiled).body if isinstance(n,ast.Assign)
    and any(isinstance(t,ast.Name) and t.id=='BOOT' for t in n.targets)]
require(len(_assignments)==1,'Exactly one admitted epoch assignment')
exec(compile(ast.fix_missing_locations(ast.Module(body=_assignments,type_ignores=[])),
    str(_physical)+':fresh_declared_epoch','exec'),globals())
PREPARATION=HERE/'baseline32k-vllm-batch-parent-preparation-v3.json'

if __name__=='__main__':
    main()
