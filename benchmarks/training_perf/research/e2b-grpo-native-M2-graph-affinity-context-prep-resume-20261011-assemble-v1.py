"""Root-only graph2 affinity-context identity binding; no authority issuance."""
import ast
import hashlib
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-graph-affinity-context-prep-resume-20261011-'
A='e2b-grpo-native-M2-graph-assembly-resume-20261011-'
G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
OLD=H/(A+'assemble-v1.py')

def original():
    raw=OLD.read_bytes();assert hashlib.sha256(raw).hexdigest()=='30b73190896f97afd0ec27852c619c1644d2c1beb1dd632b620d52e649c5dc94'
    module=ModuleType('_frozen_graph2_context_assembly');module.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(module));return module

def output_paths(schedule):
    assert schedule in ('serial','concurrent')
    return {name:str(H/(P+schedule+'-root-'+name+'-v1.json')) for name in ('packet','authority','plan','manifest','result')}

def namespace():
    module=original();ns=module.namespace()
    body=ast.get_source_segment(OLD.read_text(),next(n for n in ast.parse(OLD.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='worker_binding'))
    seams=(("path=str(H/(GRAPH+'worker-v1.py'))","path=str(H/(P+'worker-v1.py'))"),
        ("'e2b_grpo_original_K6_native_graph2_'+schedule+'_resume_20261011_gpu0_v1'",
         "'e2b_grpo_original_K6_native_graph2_affinity_context_'+schedule+'_resume_20261011_gpu0_v1'"))
    changed=body
    for a,b in seams:assert changed.count(a)==1;changed=changed.replace(a,b)
    inverse=changed
    for a,b in reversed(seams):inverse=inverse.replace(b,a)
    assert inverse==body
    scope={**vars(module),'P':P};exec(compile(changed,__file__+':owned_worker_label_only','exec'),scope)
    ns.update(__file__=str(Path(__file__).resolve()),PREFIX=P,PREP_PATH=H/(P+'preparation-v1.json'),
        _worker_binding=scope['worker_binding'],_output_paths=output_paths)
    ns['_worker_binding_source_inverse']=(body,changed,seams)
    return ns

if __name__=='__main__':namespace()['main']()
