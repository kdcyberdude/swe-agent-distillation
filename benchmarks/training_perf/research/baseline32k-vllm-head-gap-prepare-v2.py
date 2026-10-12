"""Append-only warmup eligibility repair; no root authority or GPU actions."""
import argparse,ast,hashlib,json
from pathlib import Path

H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='baseline32k-vllm-head-gap-'


def ref(path):
    path=Path(path).resolve();raw=path.read_bytes()
    assert 0<len(raw)<=2**21
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,value):
    path=H/(P+name)
    with path.open('x') as stream:stream.write(value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False)+'\n')
    return ref(path)


def wrapper(name,extra):
    old=P+name+'-v1.py';value=ref(H/old)
    return write(name+'-v2.py','''"""Default-off same frozen v1 logic with reviewed append-only v2 routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('''+repr(old)+''')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='''+repr(value['sha256'])+''':raise ValueError('Frozen v1 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
'''+extra+'''\nif __name__=='__main__':main()
''')


def sources():
    old=ref(H/(P+'observer-v1.py'))
    observer=write('observer-v2.py','''"""Single warmup eligibility guard before any batch field access; stdlib only."""
import hashlib
from pathlib import Path
from types import ModuleType
SOURCE=Path(__file__).with_name('baseline32k-vllm-head-gap-observer-v1.py')
raw=SOURCE.read_bytes()
if hashlib.sha256(raw).hexdigest()!='''+repr(old['sha256'])+''':raise ValueError('Frozen failed v1 observer')
control=ModuleType('_frozen_head_gap_v1');control.__file__=str(SOURCE);exec(compile(raw,str(SOURCE),'exec'),control.__dict__)

class HeadGapProfile(control.HeadGapProfile):
    def begin(self,runner,scheduler,batch,descriptor,dummy_run):
        # Original dummy/closed/error checks precede any batch access. A null
        # non-dummy input still earns the original diagnostic error, never data.
        if self.closed or self.error or dummy_run or batch is None:
            return control.prior.DecodeProfile.begin(self,runner,scheduler,batch,descriptor,dummy_run)
        return super().begin(runner,scheduler,batch,descriptor,dummy_run)

if __name__=='__main__':print('DEFAULT_OFF_ORIGINAL_DUMMY_ELIGIBILITY_REPAIR')
''')
    runtime=wrapper('runtime',"PROFILE=HERE/'"+P+"observer-v2.py'\nPROFILE_SHA='"+observer['sha256']+"'\ndef main():print('DEFAULT_OFF_NATIVE_M2_HEAD_GAP_V2_RUNTIME')\n")
    assembly=wrapper('assembly',"""
PREPARATION=HERE/(PREFIX+'preparation-v2.json');WORKER=HERE/(PREFIX+'worker-v2.py');SITE=HERE/(PREFIX+'site-v2.py')
_route2=_runtime_route_old.replace("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v2.py'")
require(_route2.replace("PREFIX+'runtime-v2.py'","PREFIX+'runtime-v1.py'")==_runtime_route_old,'Whole runtime provider inverse')
exec(compile(_route2,str(_physical)+':observer_v2_provider','exec'),globals())
""")
    parent=wrapper('parent',"""
PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v2.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    if _name=='authority':_old=_old.replace('180','240')
    _pairs2=(("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v2.py'"),("PREFIX+'assembly-v1.py'","PREFIX+'assembly-v2.py'"),
        ("PREFIX+'worker-v1.py'","PREFIX+'worker-v2.py'"),("PREFIX+"+chr(34)+"worker-v1.py'"+chr(34),"PREFIX+"+chr(34)+"worker-v2.py'"+chr(34)))
    _new=_old
    for _a,_b in _pairs2:_new=_new.replace(_a,_b)
    _inverse2=_new
    for _a,_b in reversed(_pairs2):_inverse2=_inverse2.replace(_b,_a)
    require(_inverse2==_old,'Whole original provider/authority inverse except v2 file routes')
    exec(compile(_new,str(_physical)+':v2_'+_name,'exec'),globals())
""")
    for name in ('worker','site'):
        text=(H/(P+name+'-v1.py')).read_text().replace(P+'assembly-v1.py',P+'assembly-v2.py').replace(ref(H/(P+'assembly-v1.py'))['sha256'],assembly['sha256'])
        write(name+'-v2.py',text)
    text=(H/(P+'controller-v1.py')).read_text().replace(P+'parent-v1.py',P+'parent-v2.py').replace(ref(H/(P+'parent-v1.py'))['sha256'],parent['sha256'])
    write('controller-v2.py',text)
    wrapper('helper',"""
PREPARATION=HERE/(PREFIX+'dispatch-preparation-v2.json')
ASSEMBLY=HERE/'baseline32k-vllm-head-gap-assembly-v2.py'
ASSEMBLY_SHA='"""+assembly['sha256']+"""'
PARENT_PREP=HERE/'baseline32k-vllm-head-gap-parent-preparation-v2.json'
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    _,PRIVATE_PREP=pinned(HERE/(PREFIX+'preparation-v2.json'))
    _,_parent_ref=pinned(PARENT_PREP);PARENT_PREP_SHA=_parent_ref['sha256']
    return _same_model_build(startup_ref,runtime_ref,manifest_id,port,output)
""")
    wrapper('root-proposals',"""
_guard_before2=_compiled
_guard_pairs2=tuple(("P+'"+name+"-v1.json'","P+'"+name+"-v2.json'") for name in ('preparation','parent-preparation','dispatch-preparation'))
for _a,_b in _guard_pairs2:
    require(_compiled.count(_a)==1,'One observer-v2 metadata route')
    _compiled=_compiled.replace(_a,_b)
_guard_inverse2=_compiled
for _a,_b in reversed(_guard_pairs2):_guard_inverse2=_guard_inverse2.replace(_b,_a)
require(_guard_inverse2==_guard_before2,'All original proposal gates unchanged')
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose');_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':warmup_v2_metadata','exec'),globals())
""")
    # Same proof with fresh source providers and the actual null/partial dummy inputs.
    text=(H/(P+'CPUproof-v1.py')).read_text().replace("P+name+'-v1.py'","P+name+'-v2.py'")
    text=text.replace("P+'*-v1.py'","P+'*-v2.py'").replace("P+'CPUproof-v1.json'","P+'CPUproof-v2.json'")
    text=text.replace("P+'preparation-v1.json'","P+'preparation-v2.json'").replace("P+'assembly-v1.py'","P+'assembly-v2.py'")
    before="    profile=observer.HeadGapProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=Clock())"
    extra="""
    actual_dummy=observer.HeadGapProfile(cuda=cuda,policy_epoch='base',enabled=True,clock=Clock())
    for dummy_batch in (None,SimpleNamespace(),SimpleNamespace(req_ids=None)):
        check('actual_null_or_partial_dummy_guard_'+str(type(dummy_batch)),
            actual_dummy.begin(None,None,dummy_batch,None,True) is None and actual_dummy.error is None
            and not actual_dummy.rows and actual_dummy.event_objects==0 and actual_dummy.active is None)
    actual_dummy.closed=True
    check('closed_null_guard_no_events',actual_dummy.begin(None,None,None,None,False) is None and actual_dummy.event_objects==0)
    actual_dummy.closed=False
    check('nondummy_null_preserves_original_error',actual_dummy.begin(None,None,None,None,False) is None
        and actual_dummy.error is not None and not actual_dummy.rows and actual_dummy.event_objects==0)
"""
    assert text.count(before)==1;text=text.replace(before,extra+before)
    write('CPUproof-v2.py',text)
    text=(H/(P+'CPUbindingproof-v1.py')).read_text().replace("P+name+'-v1.py'","P+name+'-v2.py'")
    text=text.replace("P+'observer-v1.py'","P+'observer-v2.py'").replace("P+'assembly-v1.py'","P+'assembly-v2.py'").replace("P+'worker-v1.py'","P+'worker-v2.py'")
    text=text.replace('RESUMHEADPP1HEAD14A','RESUMHEADPP1HEAD14B').replace('18823','18824').replace("P+'root-v1-'","P+'root-v2-'")
    text=text.replace("P+'runtime-v1.py'","P+'runtime-v2.py'").replace("P+'CPUbindingproof-v1.json'","P+'CPUbindingproof-v2.json'")
    write('CPUbindingproof-v2.py',text)
    print('APPEND_ONLY_V2_SOURCES_NO_AUTHORITY')


def metadata():
    proof=ref(H/(P+'CPUproof-v2.json'));v=json.loads(Path(proof['path']).read_text());assert v['status']=='PASS'
    sources=v['reviewed_new_source_sha256'];made={}
    refs={name:ref(H/(P+name+'-v2.py')) for name in ('runtime','assembly','parent','worker','site','controller','helper')}
    packet={name+'-v1.py':value for name,value in refs.items() if name!='helper'};packet['wrapper-v1.py']=refs['controller']
    for name in ('preparation','parent-preparation','dispatch-preparation'):
        value=json.loads((H/(P+name+'-v1.json')).read_text());value['source_sha256'].update(sources)
        for r in made.values():value['source_sha256'][str(Path(r['path']).relative_to(ROOT))]=r['sha256']
        value.update(source_count=len(value['source_sha256']),source_proof=proof)
        if 'packet' in value:value['packet'].update(packet)
        if name=='parent-preparation':value['private_assembly_preparation']=made['preparation']
        if name=='dispatch-preparation':value.update(private_preparation=made['preparation'],runtime_parent_preparation=made['parent-preparation'],helper=refs['helper'],wrapper=refs['controller'])
        made[name]=write(name+'-v2.json',value)
    value=json.loads((H/(P+'manifest-PREP-v1.json')).read_text());value['source_sha256'].update(sources)
    for r in made.values():value['source_sha256'][str(Path(r['path']).relative_to(ROOT))]=r['sha256']
    value.update(schema='baseline32k_native_M2_head_gap_warmup_guard_MANIFEST_PREP_v2',controller=refs['controller'],helper=refs['helper'],
        private_preparation=made['preparation'],parent_preparation=made['parent-preparation'],dispatch_preparation=made['dispatch-preparation'],
        root_proposals=ref(H/(P+'root-proposals-v2.py')),source_proof=proof,
        additional_CPU_binding_proof_pending=True,single_v1_guard_failure_corrected=True)
    value.pop('additional_CPU_binding_proof',None);value['queue']['argv'][1]=refs['controller']['path']
    print(json.dumps(write('manifest-PREP-v2.json',value)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sources',action='store_true');parser.add_argument('--metadata',action='store_true')
    args=parser.parse_args();assert not(args.sources and args.metadata)
    if args.sources:sources()
    elif args.metadata:metadata()
    else:print('DEFAULT_OFF_NO_GPU_OR_AUTHORITY')
