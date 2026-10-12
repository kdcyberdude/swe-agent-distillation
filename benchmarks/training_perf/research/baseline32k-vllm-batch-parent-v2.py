"""Original owned M2 parent, bounded to230s inside an isolated240s queue job."""
import ast,hashlib
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-native-M2-cache-metadata-recovery-resume-20261011-parent-v1.py')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='16174821f695a4af097a220449f30b391216deb11ef448b57048646d732da516':raise ValueError('Frozen M2 parent')
_profile_parent_raw=_raw
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
_before_compiled=_compiled
_profile_seams=(
 ("PREFIX = 'grpo31-native-M2-cache-metadata-recovery-resume-20261011-'","PREFIX = 'baseline32k-vllm-batch-'"),
 ('timeout_seconds=180','timeout_seconds=240'),("req['timeout_seconds'] == 180","req['timeout_seconds'] == 240"),
 ('280-(time.monotonic()-started)','330-(time.monotonic()-started)'),
 ('started + 140','started + 190'),('ready_deadline=started+140','ready_deadline=started+190'),
)
for before,after in _profile_seams:
    require(_compiled.count(before)==1,'One profile parent identity/lifetime seam')
    _compiled=_compiled.replace(before,after)
inverse=_compiled
for before,after in reversed(_profile_seams):inverse=inverse.replace(after,before)
require(inverse==_before_compiled,'Whole original M2 parent inverse except namespace/bounded lifetime')
_disk_seams=(("req['disk_free_min_gib'] == 50","req['disk_free_min_gib'] == 8"),("req['disk_output_quota_gib'] == 16","req['disk_output_quota_gib'] == 1"))
for _before,_after in _disk_seams:
    require(_compiled.count(_before)==1,'One explicit reduced disk envelope predicate')
    _compiled=_compiled.replace(_before,_after)
_tree=ast.parse(_compiled);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PREPARATION=HERE/(PREFIX+'parent-preparation-v2.json')
# Reuse the exact M2 runtime/authority functions omitted from the base _compiled body.
_old_tree=ast.parse(_profile_parent_raw)
for name in ('runtime_support','authority'):
    fn=next(n for n in _old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    body=ast.get_source_segment(_profile_parent_raw.decode(),fn)
    if name=='authority':
        changed=body.replace('180','240')
        require(changed.replace('240','180')==body,'Exact actual systemd140s command and timeout-tree inverse')
        body=changed
    exec(compile(body,str(_physical)+':'+name,'exec'),globals())


# Retain original command/resource/cleanup functions; redirect only the fresh providers.
for _route_name in ('runtime_support','authority'):
    _route_fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_route_name)
    _route_old=ast.get_source_segment(_profile_parent_raw.decode(),_route_fn)
    if _route_name=='authority':
        _route_old=_route_old.replace('180','240')
    _route_pairs=(("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v2.py'"),("PREFIX+'assembly-v1.py'","PREFIX+'assembly-v2.py'"),("PREFIX+'worker-v1.py'","PREFIX+'worker-v2.py'"),("PREFIX+"+chr(34)+"worker-v1.py'"+chr(34),"PREFIX+"+chr(34)+"worker-v2.py'"+chr(34)))
    _route_new=_route_old
    for _a,_b in _route_pairs:
        _route_new=_route_new.replace(_a,_b)
    _route_inverse=_route_new
    for _a,_b in reversed(_route_pairs):
        _route_inverse=_route_inverse.replace(_b,_a)
    require(_route_inverse==_route_old,'Exact original parent provider-route inverse')
    exec(compile(_route_new,str(_physical)+':v2_'+_route_name,'exec'),globals())

if __name__=='__main__':main()
