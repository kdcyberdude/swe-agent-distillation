"""Create-only v3 real callback lifecycle routes and held preparations."""
import argparse,ast,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;ROOT=H.parents[2];P='baseline32k-vllm-head-gap-'


def ref(path):
    path=Path(path).resolve();raw=path.read_bytes();assert 0<len(raw)<=2**21
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,value):
    path=H/(P+name)
    with path.open('x') as stream:stream.write(value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False)+'\n')
    return ref(path)


def wrapper(name,extra):
    prior=P+name+'-v2.py';value=ref(H/prior)
    return write(name+'-v3.py','''"""Default-off same frozen v2 control; v3 provider routes only."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve();_prior=_physical.with_name('''+repr(prior)+''')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='''+repr(value['sha256'])+''':raise ValueError('Frozen v2 control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
'''+extra+'''\nif __name__=='__main__':main()
''')


def sources():
    assembly=wrapper('assembly',"""
PREPARATION=HERE/(PREFIX+'preparation-v3.json');WORKER=HERE/(PREFIX+'worker-v3.py');SITE=HERE/(PREFIX+'site-v3.py')
_route3=_runtime_route_old.replace("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v3.py'")
require(_route3.replace("PREFIX+'runtime-v3.py'","PREFIX+'runtime-v1.py'")==_runtime_route_old,'Whole original runtime provider inverse')
exec(compile(_route3,str(_physical)+':actual_callback_v3_runtime','exec'),globals())
""")
    parent=wrapper('parent',"""
PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v3.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    if _name=='authority':_old=_old.replace('180','240')
    _pairs3=(("PREFIX+'runtime-v1.py'","PREFIX+'runtime-v3.py'"),("PREFIX+'assembly-v1.py'","PREFIX+'assembly-v3.py'"),
        ("PREFIX+'worker-v1.py'","PREFIX+'worker-v3.py'"),("PREFIX+"+chr(34)+"worker-v1.py'"+chr(34),"PREFIX+"+chr(34)+"worker-v3.py'"+chr(34)))
    _new=_old
    for _a,_b in _pairs3:_new=_new.replace(_a,_b)
    _route_inverse3=_new
    for _a,_b in reversed(_pairs3):_route_inverse3=_route_inverse3.replace(_b,_a)
    require(_route_inverse3==_old,'Whole original authority/provider inverse except v3 routes')
    exec(compile(_new,str(_physical)+':v3_'+_name,'exec'),globals())
""")
    for name in ('worker','site'):
        text=(H/(P+name+'-v2.py')).read_text().replace(P+'assembly-v2.py',P+'assembly-v3.py').replace(ref(H/(P+'assembly-v2.py'))['sha256'],assembly['sha256'])
        write(name+'-v3.py',text)
    text=(H/(P+'controller-v2.py')).read_text().replace(P+'parent-v2.py',P+'parent-v3.py').replace(ref(H/(P+'parent-v2.py'))['sha256'],parent['sha256'])
    write('controller-v3.py',text)
    wrapper('helper',"""
PREPARATION=HERE/(PREFIX+'dispatch-preparation-v3.json');ASSEMBLY=HERE/'baseline32k-vllm-head-gap-assembly-v3.py'
ASSEMBLY_SHA='"""+assembly['sha256']+"""';PARENT_PREP=HERE/'baseline32k-vllm-head-gap-parent-preparation-v3.json'
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    _,PRIVATE_PREP=pinned(HERE/(PREFIX+'preparation-v3.json'))
    _,_parent_ref=pinned(PARENT_PREP);PARENT_PREP_SHA=_parent_ref['sha256']
    return _same_model_build(startup_ref,runtime_ref,manifest_id,port,output)
""")
    wrapper('root-proposals',"""
_guard_before3=_compiled
_guard_pairs3=tuple(("P+'"+name+"-v2.json'","P+'"+name+"-v3.json'") for name in ('preparation','parent-preparation','dispatch-preparation'))
for _a,_b in _guard_pairs3:
    require(_compiled.count(_a)==1,'One actual lifecycle v3 metadata route')
    _compiled=_compiled.replace(_a,_b)
_guard_inverse3=_compiled
for _a,_b in reversed(_guard_pairs3):_guard_inverse3=_guard_inverse3.replace(_b,_a)
require(_guard_inverse3==_guard_before3,'All original proposal guards unchanged')
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose');_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':lifecycle_v3_metadata','exec'),globals())
""")
    text=(H/(P+'CPUproof-v2.py')).read_text()
    text=text.replace("path=H/(P+name+'-v2.py')","path=H/(P+name+('-v2.py' if name=='observer' else '-v3.py'))")
    text=text.replace("P+'*-v2.py'","P+'*-v3.py'").replace("P+'CPUproof-v2.json'","P+'CPUproof-v3.json'")
    text=text.replace("P+'preparation-v2.json'","P+'preparation-v3.json'").replace("P+'assembly-v2.py'","P+'assembly-v3.py'")
    before="    for method in ('profile_method','sample_method','head_methods'):"
    text=text.replace(before,"    for method in ('profile_method','sample_method','head_methods','sample_tokens_method'):")
    before="    sources={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()"
    extra="""
    lifecycle=json.loads((H/(P+'CPUlifecycleproof-v3.json')).read_text())
    check('actual_whole_two_method_lifecycle_source_proof',lifecycle['status']=='PASS'
        and lifecycle['whole_actual_source_methods']==['execute_model','sample_tokens','sample']
        and lifecycle['GPU_execution'] is False and len(lifecycle['results'])==8)
"""
    assert text.count(before)==1;text=text.replace(before,extra+before)
    write('CPUproof-v3.py',text)
    print('DEFAULT_OFF_V3_ACTUAL_CALLBACK_SOURCES_CREATED')


def metadata():
    proof=ref(H/(P+'CPUproof-v3.json'));value=json.loads(Path(proof['path']).read_text());assert value['status']=='PASS'
    sources=value['reviewed_new_source_sha256'];made={}
    refs={name:ref(H/(P+name+'-v3.py')) for name in ('runtime','assembly','parent','worker','site','controller','helper')}
    packet={name+'-v1.py':refvalue for name,refvalue in refs.items() if name!='helper'};packet['wrapper-v1.py']=refs['controller']
    lifecycle=ref(H/(P+'CPUlifecycleproof-v3.json'))
    for name in ('preparation','parent-preparation','dispatch-preparation'):
        value=json.loads((H/(P+name+'-v2.json')).read_text());value['source_sha256'].update(sources)
        value['source_sha256'][str(Path(lifecycle['path']).relative_to(ROOT))]=lifecycle['sha256']
        for r in made.values():value['source_sha256'][str(Path(r['path']).relative_to(ROOT))]=r['sha256']
        value.update(source_count=len(value['source_sha256']),source_proof=proof,actual_native_callback_CPU_proof=lifecycle)
        if 'packet' in value:value['packet'].update(packet)
        if name=='parent-preparation':value['private_assembly_preparation']=made['preparation']
        if name=='dispatch-preparation':value.update(private_preparation=made['preparation'],runtime_parent_preparation=made['parent-preparation'],helper=refs['helper'],wrapper=refs['controller'])
        made[name]=write(name+'-v3.json',value)
    value=json.loads((H/(P+'manifest-PREP-v2.json')).read_text());value['source_sha256'].update(sources)
    for r in made.values():value['source_sha256'][str(Path(r['path']).relative_to(ROOT))]=r['sha256']
    value['source_sha256'][str(Path(lifecycle['path']).relative_to(ROOT))]=lifecycle['sha256']
    value.update(schema='baseline32k_native_M2_head_gap_actual_callback_MANIFEST_PREP_v3',controller=refs['controller'],helper=refs['helper'],
        private_preparation=made['preparation'],parent_preparation=made['parent-preparation'],dispatch_preparation=made['dispatch-preparation'],
        root_proposals=ref(H/(P+'root-proposals-v3.py')),source_proof=proof,actual_native_callback_CPU_proof=lifecycle,
        actual_callback_lifecycle_required=True,nonempty_phase_guard_before_promotion=True)
    value.pop('additional_CPU_binding_proof',None);value['queue']['argv'][1]=refs['controller']['path']
    print(json.dumps(write('manifest-PREP-v3.json',value)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sources',action='store_true');parser.add_argument('--metadata',action='store_true')
    args=parser.parse_args();assert not(args.sources and args.metadata)
    if args.sources:sources()
    elif args.metadata:metadata()
    else:print('DEFAULT_OFF_NO_GPU_OR_AUTHORITY')
