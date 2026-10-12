"""Create-only passive observer packet and held metadata; never admit/dispatch."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
H=Path(__file__).resolve().parent
P='baseline32k-vllm-head-gap-'
B='baseline32k-vllm-batch-'


def require(ok,message):
    if not ok:raise ValueError(message)


def ref(path):
    path=Path(path).resolve();raw=path.read_bytes()
    require(0<len(raw)<=2**21,'Bounded source or metadata')
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def write(name,value):
    path=H/(P+name)
    text=value if isinstance(value,str) else json.dumps(value,indent=2,allow_nan=False)+'\n'
    with path.open('x') as stream:stream.write(text)
    return ref(path)


def load(path):
    spec=importlib.util.spec_from_file_location('_head_gap_'+Path(path).stem,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def wrapper(prior,name,extra):
    value=ref(H/prior)
    return write(name,'''"""Default-off same original actor/identity/cleanup; new private observer routes."""
import ast,hashlib,json
from pathlib import Path
_physical=Path(__file__).resolve()
_prior=_physical.with_name('''+repr(prior)+''')
_raw=_prior.read_bytes()
if hashlib.sha256(_raw).hexdigest()!='''+repr(value['sha256'])+''':raise ValueError('Frozen reviewed original control')
_tree=ast.parse(_raw);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
'''+extra+'''\nif __name__=='__main__':main()
''')


def sources():
    assembly_text=(H/(B+'assembly-v2.py')).read_text()
    replacements=[("PREFIX='"+B+"'","PREFIX='"+P+"'"),
        ("PREFIX+'preparation-v2.json'","PREFIX+'preparation-v1.json'"),
        ("PREFIX+'worker-v2.py'","PREFIX+'worker-v1.py'"),
        ("PREFIX+'site-v2.py'","PREFIX+'site-v1.py'"),
        ("_runtime_route_new = _runtime_route_old.replace(\"PREFIX+'runtime-v1.py'\", \"PREFIX+'runtime-v2.py'\")","_runtime_route_new = _runtime_route_old"),
        ("_runtime_route_new.replace(\"PREFIX+'runtime-v2.py'\", \"PREFIX+'runtime-v1.py'\")==_runtime_route_old","_runtime_route_new==_runtime_route_old")]
    for before,after in replacements:
        require(assembly_text.count(before)==1,'One exact assembly route');assembly_text=assembly_text.replace(before,after)
    assembly=write('assembly-v1.py',assembly_text)
    parent=wrapper(B+'parent-v3.py','parent-v1.py',"""
_parent_before=_compiled
_parent_old="PREFIX = 'baseline32k-vllm-batch-'"
_parent_new="PREFIX = 'baseline32k-vllm-head-gap-'"
require(_compiled.count(_parent_old)==1,'One parent namespace route')
_compiled=_compiled.replace(_parent_old,_parent_new)
require(_compiled.replace(_parent_new,_parent_old)==_parent_before,'Whole admitted boot/cleanup parent inverse')
_tree=ast.parse(_compiled);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())
PREPARATION=HERE/'baseline32k-vllm-head-gap-parent-preparation-v1.json'
for _name in ('runtime_support','authority'):
    _fn=next(n for n in ast.parse(_profile_parent_raw).body if isinstance(n,ast.FunctionDef) and n.name==_name)
    _old=ast.get_source_segment(_profile_parent_raw.decode(),_fn)
    _new=_old.replace('180','240') if _name=='authority' else _old
    require(_name!='authority' or _new.replace('240','180')==_old,'Whole authority timeout inverse')
    exec(compile(_new,str(_physical)+':head_gap_'+_name,'exec'),globals())
""")
    worker_text=(H/(B+'worker-v2.py')).read_text().replace(B+'assembly-v2.py',P+'assembly-v1.py').replace(ref(H/(B+'assembly-v2.py'))['sha256'],assembly['sha256'])
    site_text=(H/(B+'site-v2.py')).read_text().replace(B+'assembly-v2.py',P+'assembly-v1.py').replace(ref(H/(B+'assembly-v2.py'))['sha256'],assembly['sha256'])
    write('worker-v1.py',worker_text);write('site-v1.py',site_text)
    controller_text=(H/(B+'controller-v3.py')).read_text().replace(B+'parent-v3.py',P+'parent-v1.py').replace(ref(H/(B+'parent-v3.py'))['sha256'],parent['sha256'])
    write('controller-v1.py',controller_text)
    helper_text=(H/(B+'helper-v2.py')).read_text()
    helper_text=helper_text.replace("PREFIX='"+B+"'","PREFIX='"+P+"'")
    helper_text=helper_text.replace("PREFIX+'dispatch-preparation-v2.json'","PREFIX+'dispatch-preparation-v1.json'")
    helper_text=helper_text.replace(B+'assembly-v2.py',P+'assembly-v1.py').replace(ref(H/(B+'assembly-v2.py'))['sha256'],assembly['sha256'])
    helper_text=helper_text.replace(B+'parent-preparation-v2.json',P+'parent-preparation-v1.json').replace(B+'preparation-v2.json',P+'preparation-v1.json')
    start=helper_text.index('_fresh_original_build_current_manifest=build_current_manifest')
    stop=helper_text.index("if __name__=='__main__':main()",start)
    helper_text=helper_text[:start]+'''# New private PREP routes; earned current-boot identity references remain unchanged.
_same_model_build=build_current_manifest
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    _,PRIVATE_PREP=pinned(HERE/(PREFIX+'preparation-v1.json'))
    _,parent_ref=pinned(PARENT_PREP);PARENT_PREP_SHA=parent_ref['sha256']
    return _same_model_build(startup_ref,runtime_ref,manifest_id,port,output)

'''+helper_text[stop:]
    write('helper-v1.py',helper_text)
    proposals=wrapper(B+'root-proposals-v3.py','root-proposals-v1.py',"""
_head_proposal_before=_compiled
_head_pairs=(("P='baseline32k-vllm-batch-'","P='baseline32k-vllm-head-gap-'"),
    ("P+'preparation-v2.json'","P+'preparation-v1.json'"),
    ("P+'parent-preparation-v3.json'","P+'parent-preparation-v1.json'"),
    ("P+'dispatch-preparation-v3.json'","P+'dispatch-preparation-v1.json'"))
for _a,_b in _head_pairs:
    require(_compiled.count(_a)==1,'One head-gap proposal route')
    _compiled=_compiled.replace(_a,_b)
_head_inverse=_compiled
for _a,_b in reversed(_head_pairs):_head_inverse=_head_inverse.replace(_b,_a)
require(_head_inverse==_head_proposal_before,'All original boot/stat/model/authority proposal guards preserved')
P='baseline32k-vllm-head-gap-'
_fn=next(n for n in ast.parse(_compiled).body if isinstance(n,ast.FunctionDef) and n.name=='propose')
_fn.name='_native_propose'
exec(compile(ast.fix_missing_locations(ast.Module(body=[_fn],type_ignores=[])),str(_physical)+':head_gap_proposals','exec'),globals())
""")
    print(json.dumps(dict(status='SOURCES_ONLY_DEFAULT_OFF',proposals=proposals)))


def metadata():
    proof=ref(H/(P+'CPUproof-v1.json'));proof_value=json.loads(Path(proof['path']).read_text())
    require(proof_value['status']=='PASS','CPU proof before held metadata')
    new_sources=proof_value['reviewed_new_source_sha256']
    refs={name:ref(H/(P+name+'-v1.py')) for name in ('runtime','assembly','parent','worker','site','controller','helper')}
    packet={name+'-v1.py':value for name,value in refs.items() if name!='helper'};packet['wrapper-v1.py']=refs['controller']
    made={}
    for name,prior in [('preparation',B+'preparation-v2.json'),('parent-preparation',B+'parent-preparation-v3.json'),('dispatch-preparation',B+'dispatch-preparation-v3.json')]:
        value=json.loads((H/prior).read_text());value['source_sha256'].update(new_sources)
        for refname in made.values():value['source_sha256'][str(Path(refname['path']).relative_to(ROOT))]=refname['sha256']
        value.update(source_count=len(value['source_sha256']),source_proof_passed=True,source_proof=proof)
        if 'packet' in value:value['packet'].update(packet)
        if name=='parent-preparation':value['private_assembly_preparation']=made['preparation']
        if name=='dispatch-preparation':
            value.update(private_preparation=made['preparation'],runtime_parent_preparation=made['parent-preparation'],helper=refs['helper'],wrapper=refs['controller'])
        value['head_gap_observer_contract']=dict(default_off=True,maximum_decode_batches=32,
            maximum_actual_rows=64,maximum_CUDA_events=192,maximum_collection_seconds=30,
            sampling_arithmetic_copies_synchronization_and_durable_ack_unchanged=True,
            CUDA_framework_or_GPU_execution_by_preparer=False)
        made[name]=write(name+'-v1.json',value)
    old=json.loads((H/(B+'manifest-PREP-v3.json')).read_text())
    old.update(schema='baseline32k_native_M2_head_gap_MANIFEST_PREP_v1',controller=refs['controller'],helper=refs['helper'],
        private_preparation=made['preparation'],parent_preparation=made['parent-preparation'],dispatch_preparation=made['dispatch-preparation'],
        root_proposals=ref(H/(P+'root-proposals-v1.py')),source_proof=proof)
    old['source_sha256'].update(new_sources)
    for value in made.values():old['source_sha256'][str(Path(value['path']).relative_to(ROOT))]=value['sha256']
    old['queue']['argv'][1]=refs['controller']['path']
    old['head_gap_observer_contract']=dict(maximum_decode_batches=32,maximum_actual_rows=64,
        maximum_CUDA_events=192,maximum_collection_seconds=30,source_changes='passive AST stage calls and bounded measurement cleanup only',
        CUDA_events=['model_forward','vocabulary_head','actual_native_sampler'],
        nested_wall_intervals=['raw_logits_existing_D2H','independent_FP32_current_density','raw_logits_CPU_sha256',
            'immutable_actor_manifest_file_sha256','existing_receipt_file_sha256','ordinary_actual_q_postprocess','durable_token_write'],
        unchanged_witnesses=['original actual-q','independent current full vocabulary density','raw logits before/after hashes',
            'token append','durable per-token fsync','resident/native finish','HTTP completion','M2 seeds and slot witnesses'],
        timing_comparison_qualified=False,no_new_sync_or_tensor_copy=True)
    prep=write('manifest-PREP-v1.json',old)
    print(json.dumps(dict(status='HELD_FRESH_ROOT_REVIEW_AND_AUTHORITY',preparation=prep)))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--sources',action='store_true');parser.add_argument('--metadata',action='store_true')
    args=parser.parse_args();require(not(args.sources and args.metadata),'Sequential source/proof/metadata')
    if args.sources:sources()
    elif args.metadata:metadata()
    else:print('DEFAULT_OFF_NO_AUTHORITY_OR_GPU_DISPATCH')
