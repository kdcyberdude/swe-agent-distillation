"""Default-off native M2 first-two diagnostic with the original owned cleanup."""
import ast
import copy
import hashlib
from pathlib import Path

_physical=Path(__file__).resolve()
_prior=_physical.with_name('grpo31-original-M1-request-schema-recovery-resume-20261011-parent-v1.py')
_raw=_prior.read_bytes()
if len(_raw)!=5320 or hashlib.sha256(_raw).hexdigest()!='f30ea161102a1285a966b5252cf83acd8a62a172bf0081e3e957a1d6d0fc2ac5':raise ValueError('Frozen original owned native request parent')
_tree=ast.parse(_raw);_entry=_tree.body.pop()
if not(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'"):raise ValueError('Exact original final entry')
exec(compile(_tree,str(_physical),'exec'),globals())
_original_compiled=_compiled
_seams=(
 ("PREFIX = 'grpo31-original-M1-request-schema-recovery-resume-20261011-'","PREFIX = 'grpo31-native-M2-cache-metadata-recovery-resume-20261011-'"),
 ('timeout_seconds=300','timeout_seconds=180'),
 ('len(cpus) == len(set(cpus)) == 8','len(cpus) == len(set(cpus)) == 2'),
 ("req['cpu_threads'] == 8 and req['host_ram_peak_gib_estimate'] == 64","req['cpu_threads'] == 2 and req['host_ram_peak_gib_estimate'] == 49"),
 ("req['timeout_seconds'] == 4500","req['timeout_seconds'] == 180"),
 ('425-(time.monotonic()-started)','280-(time.monotonic()-started)'),
 ('started + 320','started + 140'),
 ('ready_deadline=started+270','ready_deadline=started+140'),
 ("schema='grpo31_original_M1_private_runtime_parent_result_v1'","schema='grpo31_original_K6_native_M2_private_runtime_parent_result_v1'"),
 )
_compiled=_original_compiled
for _before,_after in _seams:
    require(_compiled.count(_before)==1,'One declared native M2 parent seam')
    _compiled=_compiled.replace(_before,_after)
_inverse=_compiled
for _before,_after in reversed(_seams):_inverse=_inverse.replace(_after,_before)
require(_inverse==_original_compiled,'Whole original owned parent inverse except declared M2 identities and bounded resources')
_tree=ast.parse(_compiled);_entry=_tree.body.pop()
require(isinstance(_entry,ast.If) and ast.unparse(_entry.test)=="__name__ == '__main__'",'Exact inherited main remains last')
exec(compile(_tree,str(_physical),'exec'),globals())
PREPARATION=HERE/(PREFIX+'parent-preparation-v1.json')

def runtime_support():
    ref=packet('runtime-v1.py');path=HERE/(PREFIX+'runtime-v1.py')
    require(ref['path']==str(path),'Exact private M2 runtime path')
    raw=frozen(path,ref['sha256']);require(len(raw)==ref['bytes'],'Exact runtime bytes')
    module=ModuleType('_private_native_M2_runtime');module.__file__=str(path)
    exec(compile(raw,str(path),'exec'),vars(module));return module

def authority():
    module=_original_authority();assembly=packet('assembly-v1.py');worker=packet('worker-v1.py')
    require(assembly['path']==str(HERE/(PREFIX+'assembly-v1.py')) and worker['path']==str(HERE/(PREFIX+'worker-v1.py')),'Exact M2 providers')
    module.ASSEMBLY=Path(assembly['path']);module.ASSEMBLY_SHA=assembly['sha256']
    prior=module.load(module.PRIOR,module.PRIOR_SHA);original=frozen(module.PRIOR,module.PRIOR_SHA).decode()
    fn=next(n for n in ast.parse(original).body if isinstance(n,ast.FunctionDef) and n.name=='owned_startup_command')
    body=ast.get_source_segment(original,fn)
    seams=(
      ("'grpo31-private-actor-megakernel-startup-resume-20261011-worker-v1.py'","'"+PREFIX+"worker-v1.py'"),
      ("req['timeout_seconds']==4500","req['timeout_seconds']==180"),
      ("req['cpu_threads']==8 and req['host_ram_peak_gib_estimate']==64","req['cpu_threads']==2 and req['host_ram_peak_gib_estimate']==49"),
      ('len(cpus)==8 and len(set(cpus))==8','len(cpus)==2 and len(set(cpus))==2'),
      ('NUM_THREADS=8','NUM_THREADS=2'),
      ('RuntimeMaxSec=300','RuntimeMaxSec=180'),
    )
    changed=body
    for before,after in seams:
        require(changed.count(before)==(3 if before=='NUM_THREADS=8' else 1),'Declared M2 owned command seam')
        changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before)
    require(inverse==body,'Whole actual owned command inverse except M2 worker/resource/lifetime')
    namespace=dict(prior.__dict__)
    def bounded_timeout_tree():
        tree=prior.owned_timeout_tree();before=ast.dump(tree,include_attributes=False);count=0
        for node in ast.walk(tree):
            if isinstance(node,ast.keyword) and node.arg=='timeout_seconds' and isinstance(node.value,ast.Constant) and node.value.value==300:node.value.value=180;count+=1
        inverse=copy.deepcopy(tree)
        for node in ast.walk(inverse):
            if isinstance(node,ast.keyword) and node.arg=='timeout_seconds' and isinstance(node.value,ast.Constant) and node.value.value==180:node.value.value=300
        require(count==1 and ast.dump(inverse,include_attributes=False)==before,'Exact original systemd timeout inverse')
        return ast.fix_missing_locations(tree)
    namespace['owned_timeout_tree']=bounded_timeout_tree
    exec(compile(changed,str(module.PRIOR)+':native_M2_owned_command','exec'),namespace)
    def command(manifest,cpus):
        path=Path(worker['path']);_,ref=prior.metadata(path,worker['sha256'])
        require(ref==worker and manifest['source_sha256'].get(str(path.relative_to(ROOT)))==worker['sha256'],'Exact native M2 worker and sealed source pin')
        return namespace['owned_startup_command'](manifest,cpus)
    module.owned_startup_command=command
    module._command_prior=prior;module._original_command_source=body;module._repaired_command_source=changed
    return module

if __name__=='__main__':main()
