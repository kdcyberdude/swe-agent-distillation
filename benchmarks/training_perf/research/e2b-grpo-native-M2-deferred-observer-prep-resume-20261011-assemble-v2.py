"""Only passive timing source/version bindings over immutable authority V1."""
import hashlib
from pathlib import Path
from types import ModuleType
H=Path(__file__).resolve().parent
P='e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-'
OLD=H/(P+'assemble-v1.py')
OLD_SHA='f8f062ea261d09afa03d682fb1f0d05652a621da1c943bc532f9d69437abe491'

def require(ok,message):
    if not ok:raise ValueError(message)

def original():
    raw=OLD.read_bytes();require(hashlib.sha256(raw).hexdigest()==OLD_SHA,'Exact frozen passive authority helper')
    m=ModuleType('_passive_authority_v1');m.__file__=str(OLD)
    exec(compile(raw,str(OLD),'exec'),vars(m));return m

def worker_binding(products):
    command=products['manifest']['command'];path=str(H/(P+'worker-v2.py'))
    require(command[1]==str(H/(P+'worker-v1.py')) and path in products['manifest']['source_sha256'],'Exact reviewed timing worker source replacement')
    products['manifest']['command']=[command[0],path,*command[2:]]
    schedule=products['plan']['request_schedule'];require(schedule in ('serial','concurrent'),'Exact named passive cohort')
    products['manifest']['label']='e2b_grpo_original_K6_passive_native_'+schedule+'_timing_resume_20261011_gpu0_v2'

def output_paths(schedule):
    require(schedule in ('serial','concurrent'),'Exact literal passive output cohort')
    root='e2b-grpo-native-M2-passive-'+schedule+'-root-resume-20261011-'
    return {name:str(H/(root+name+'-v2.json')) for name in ('packet','authority','plan','manifest','result')}

def source():
    module=original();before=module.source()[0];after=before
    seams=[("PREP_PATH=HERE/(PREFIX+'preparation-v1.json')","PREP_PATH=HERE/(PREFIX+'preparation-v2.json')"),
        ("    return products","    _worker_binding(products)\n    return products"),
        ("decision,cost,dispatch=[reads.metadata(refs[key]) for key in ('decision','cost','dispatch')]",
         "decision,cost,dispatch=[reads.metadata(refs[key]) for key in ('decision','cost','dispatch')]\n    OUTPUTS.clear();OUTPUTS.update(_output_paths(dispatch['request_schedule']))\n    require(all(not Path(p).exists() and not Path(p).is_symlink() for p in OUTPUTS.values()), 'All fresh named schedule products')")]
    seams += [(name+'-v1.json',name+'-v2.json') for name in ('packet','authority','plan','manifest','result')]
    for a,b in seams:
        require(after.count(a)==1,'One timing identity-only authority seam');after=after.replace(a,b,1)
    restored=after
    for a,b in reversed(seams):restored=restored.replace(b,a,1)
    require(restored==before,'Whole passive V1 authority inverse; all actual diagnostic/owner/model/stat/lease/cost predicates unchanged')
    return after,before,seams

def namespace():
    module=original();code,_,_=source()
    ns=dict(__name__='_passive_timing_authority_v2',__file__=str(Path(__file__).resolve()),
        _passive_template=module.passive_template,_worker_binding=worker_binding,_output_paths=output_paths)
    exec(compile(code,str(OLD)+':timing-data-bindings-only','exec'),ns);return ns

if __name__=='__main__':namespace()['main']()
