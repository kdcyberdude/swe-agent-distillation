"""Append-only v2 sources and root-only fresh-identity metadata binding."""
import argparse
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-vllm-batch-'


def require(value,message):
    if not value:
        raise ValueError(message)


def ref(path):
    raw=Path(path).read_bytes()
    require(0<len(raw)<=2**21,'Bounded source/metadata')
    return dict(path=str(Path(path).resolve()),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read_ref(value):
    require(ref(value['path'])==value,'Exact metadata reference')
    return json.loads(Path(value['path']).read_bytes())


def control_values(bundle,current_ref,review_ref):
    old='grpo31-native-M2-cache-root-review-resume-20261011-'
    startup=json.loads((HERE/(old+'root-startup-authority-v1.json')).read_text())
    runtime=json.loads((HERE/(old+'root-runtime-authority-v1.json')).read_text())
    parent=json.loads((HERE/(old+'root-parent-permit-v1.json')).read_text())
    native=read_ref(bundle['native_library'])
    startup.update(root_authorized_once=False,root_lifecycle_admitted=False,
        root_model_identity_ref=bundle['model_bridge'],root_current_boot_authority_preparation=current_ref,
        root_current_boot_authority_review_ref=review_ref,
        root_native_library=dict(path=native['path'],stat=native['stat'],sha256=native['sha256']))
    runtime.update(root_authorized_once=False,source_review_passed=False)
    parent.update(root_authorized_once=False,source_review_passed=False,
        native_library_hash=bundle['native_library'],root_current_boot_authority_review=review_ref,
        exclusive_GPU0_queue_reservation_held_until_terminal=False,queue_lab_EX_handoff_admitted=False)
    return dict(startup=startup,runtime=runtime,parent=parent)


def write(name,value):
    path=HERE/(PREFIX+name)
    text=json.dumps(value,indent=2,allow_nan=False)+'\n' if not isinstance(value,str) else value
    with path.open('x') as stream:
        stream.write(text)
    return ref(path)


def create_sources():
    inverses={}
    def clone(name,replacements=(),extra=''):
        source=HERE/(PREFIX+name+'-v1.py')
        original=source.read_text()
        text=original
        for before,after in replacements:
            require(before in text,'Exact declared v2 route: '+before)
            text=text.replace(before,after)
        inverse=text
        for before,after in reversed(replacements):
            inverse=inverse.replace(after,before)
        require(inverse==original,'Original v1 source inverse')
        if extra:
            tree=ast.parse(text)
            entry=tree.body[-1]
            require(isinstance(entry,ast.If) and ast.unparse(entry.test)=="__name__ == '__main__'",'Original final entry')
            start=text.index(ast.get_source_segment(text,entry))
            text=text[:start]+extra+'\n'+text[start:]
        target=write(name+'-v2.py',text)
        inverses[name]=dict(original=ref(source),successor=target,
            replacements=[dict(before=b,after=a) for b,a in replacements],source_inverse=True,
            appended_route_source=extra or None)
        return target
    runtime=clone('runtime')
    assembly_extra="""
# Inherited M2 factories use packet aliases; only the new immutable file route changes.
_runtime_route_raw = _physical.with_name('grpo31-original-K6-native-M2-actor-prep-resume-20261011-assembly-v1.py').read_bytes()
require(hashlib.sha256(_runtime_route_raw).hexdigest()=='4f40e4f982c560a99aafc1ae20778080db5c7b66ee92e8d407efbe3af6616c92','Exact original M2 runtime provider source')
_runtime_route_source = _runtime_route_raw.decode()
_runtime_route_fn = next(n for n in ast.parse(_runtime_route_source).body if isinstance(n,ast.FunctionDef) and n.name=='runtime')
_runtime_route_old = ast.get_source_segment(_runtime_route_source,_runtime_route_fn)
_runtime_route_new = _runtime_route_old.replace("PREFIX+'runtime-v1.py'", "PREFIX+'runtime-v2.py'")
require(_runtime_route_new.replace("PREFIX+'runtime-v2.py'", "PREFIX+'runtime-v1.py'")==_runtime_route_old, 'Exact M2 runtime-route inverse')
exec(compile(_runtime_route_new,str(_physical)+':v2_runtime_route','exec'),globals())
"""
    assembly=clone('assembly',[("PREFIX+'preparation-v1.json'","PREFIX+'preparation-v2.json'"),
        ("PREFIX+'worker-v1.py'","PREFIX+'worker-v2.py'"),("PREFIX+'site-v1.py'","PREFIX+'site-v2.py'")],assembly_extra)
    parent_extra="""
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
"""
    parent=clone('parent',[("PREFIX+'parent-preparation-v1.json'","PREFIX+'parent-preparation-v2.json'")],parent_extra)
    old_assembly=ref(HERE/(PREFIX+'assembly-v1.py'))['sha256']
    old_parent=ref(HERE/(PREFIX+'parent-v1.py'))['sha256']
    worker=clone('worker',[(PREFIX+'assembly-v1.py',PREFIX+'assembly-v2.py'),(old_assembly,assembly['sha256'])])
    site=clone('site',[(PREFIX+'assembly-v1.py',PREFIX+'assembly-v2.py'),(old_assembly,assembly['sha256'])])
    controller=clone('controller',[(PREFIX+'parent-v1.py',PREFIX+'parent-v2.py'),(old_parent,parent['sha256'])])
    current=ref(HERE/(PREFIX+'current-authority-v2.py'))
    helper_extra="""
_fresh_original_build_current_manifest=build_current_manifest
def build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output):
    global PARENT_PREP_SHA,PRIVATE_PREP
    refs=current().current_bindings()
    PARENT_PREP_SHA=refs['parent_preparation']['sha256']
    PRIVATE_PREP=refs['private_preparation']
    require(PRIVATE_PREP['path']==str(HERE/(PREFIX+'preparation-v2.json')) and refs['parent_preparation']['path']==str(PARENT_PREP),'Exact fresh v2 metadata routes')
    return _fresh_original_build_current_manifest(startup_ref,runtime_ref,manifest_id,port,output)
"""
    helper=clone('helper',[("PREFIX+'dispatch-preparation-v1.json'","PREFIX+'dispatch-preparation-v2.json'"),
        ('grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py',PREFIX+'current-authority-v2.py'),
        ('5adaf9cb2ea648cbd522aa3adda847f95f354acd5527775d4fc97c9139eb6573',current['sha256']),
        (PREFIX+'assembly-v1.py',PREFIX+'assembly-v2.py'),(old_assembly,assembly['sha256']),
        (PREFIX+'parent-preparation-v1.json',PREFIX+'parent-preparation-v2.json'),
        (PREFIX+'preparation-v1.json',PREFIX+'preparation-v2.json')],helper_extra)
    write('source-inverse-v2.json',dict(schema='baseline32k_vllm_batch_append_only_routes_v2',
        exact_routes=inverses,original_math_model_boot_and_cleanup_gates_preserved=True,
        fresh_identity_binding_required=True,no_authority_issued=True,no_GPU_dispatched=True))
    producer=ref(HERE/(PREFIX+'boot-producer-v2.py'))
    write('identity-cost-PREP-v2.json',dict(schema='baseline32k_vllm_currentboot_identity_ROOT_COST_v2',
        root_authorized_identity_only=False,source_review_passed=False,producer_sha256=producer['sha256'],
        wall_limit_seconds=30,model_payload_bytes_limit=0,small_full_hash_bytes_limit=109929488,
        model_header_bytes_limit=266888,host_RAM_limit_GiB=2,artifact_limit_MiB=2,
        inference_admission=False,decision='Bind new host boot to immutable interpreter/native full hashes and earned-model stat/header; preserve previous boot receipts. No actor launch.',
        future_root_command=['/usr/bin/python3',producer['path'],'--produce','--root-cost','ROOT_ISSUED_COST_JSON']))
    write('manifest-HELD-v2.json',dict(schema='baseline32k_vllm_native_M2_CURRENTBOOT_MANIFEST_HELD_v2',
        status='HELD_ROOT_CURRENTBOOT_IDENTITY_AND_SOURCE_REVIEW',controller=controller,helper=helper,
        required_identity_producer=producer,original_v1_packet=ref(HERE/(PREFIX+'manifest-PREP-v1.json')),
        original_context_and_sampling_unchanged=True,old_measurement_boot='16a0d926-5510-458c-b152-0d03b3cbc079',
        current_boot_observation_not_full_model_rehash=True,queue_seconds=340,
        no_AP_issued=True,no_actor_started=True,no_GPU_dispatched=True,
        source_refs=[runtime,assembly,parent,worker,site,controller,helper,current,producer,ref(Path(__file__))],
        remaining=['CPUproof-v2 source checks','Root identity-only cost and producer','Root currentboot source review',
            'prepare-v2 --bind-identity actualbundle --current-review ROOTREVIEW','Fresh original-schema startup/M2/parent admission and sealed manifest']))
    print('APPEND_ONLY_V2_SOURCES_READY_NO_AUTHORITY')


def bind_identity(bundle_path,review_path):
    bundle,bundle_ref=json.loads(Path(bundle_path).read_text()),ref(bundle_path)
    boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    require(bundle['schema']=='baseline32k_vllm_currentboot_identity_bundle_v2' and bundle['passed'] is True
        and bundle['boot_id']==boot and bundle['actor_authorized'] is False,'Genuine root-produced fresh identity evidence')
    model=read_ref(bundle['model_bridge'])
    native=read_ref(bundle['native_library'])
    interpreter=read_ref(bundle['interpreter'])
    require(model['boot_id']==native['boot_id']==interpreter['boot_id']==boot,'Same fresh identity observation boot')
    require(native['full_hash_passes']==1 and native['read_bytes']==native['stat'][2]
        and interpreter['full_passes']==1 and interpreter['read_bytes']==interpreter['stat'][2], 'Fresh small full payload hashes, not relabeled old receipts')
    require(model['new_full_payload_rehashed'] is False and model['model_payload_bytes_read_this_invocation']==0
        and model['retained_root_full_hash_observed_boot_id']!=boot,'Historical full model hash remains explicit')
    review_ref=ref(review_path)
    review=read_ref(review_ref)
    require(review['source_review_passed'] is True and not review.get('blockers')
        and review['boot_id']==boot and review['identity_bundle']==bundle_ref,'Exact separate root currentboot source review')
    proof_ref=ref(HERE/(PREFIX+'CPUproof-final-v2.json'))
    proof=read_ref(proof_ref)
    require(proof['status']=='PASS','V2 CPU source proof')
    sources=proof['reviewed_new_source_sha256']
    for path,digest in sources.items():
        require(ref(ROOT/path)['sha256']==digest,'V2 source still matches proof')
    old_diag=HERE/'grpo31-current-boot-startup-authority-resume-20261011-diagnostic-plan-v1.json'
    diagnostic=json.loads(old_diag.read_text())
    diagnostic['retained_full_hash_receipt']=bundle['model_bridge']
    diagnostic['source_sha256'].update(sources)
    for value in (bundle['model_bridge'],bundle['native_library'],bundle['interpreter']):
        diagnostic['source_sha256'][str(Path(value['path']).relative_to(ROOT))]=value['sha256']
    diagnostic['current_boot_identity_bundle']=bundle_ref
    diagnostic['identity_scope']='Current metadata boot plus explicitly historical earned model full hash; fresh native/interpreter full hashes.'
    diag_ref=write('diagnostic-plan-v2.json',diagnostic)
    old_current=HERE/'grpo31-current-boot-startup-authority-resume-20261011-preparation-v2.json'
    current=json.loads(old_current.read_text())
    current['source_sha256'].update(diagnostic['source_sha256'])
    current['source_sha256'][str(Path(diag_ref['path']).relative_to(ROOT))]=diag_ref['sha256']
    current.update(source_proof_passed=True,currentboot_identity_bundle=bundle_ref,
        checkpoint_bridge=bundle['model_bridge'],fresh_root_source_review=review_ref,source_proof=proof_ref)
    current_ref=write('current-preparation-v2.json',current)
    values=control_values(bundle,current_ref,review_ref)
    values['startup']['original_diagnostic_packet']=diag_ref
    template_refs={name:write('control-'+name+'-v2.json',value) for name,value in values.items()}
    template_refs['interpreter']=bundle['interpreter']
    template_ref=write('control-templates-v2.json',dict(
        schema='baseline32k_vllm_fresh_identity_CONTROL_TEMPLATES_v2',actor_authorized=False,
        refs=template_refs,boot_id=boot,identity_bundle=bundle_ref))
    refs={name:ref(HERE/(PREFIX+name+'-v2.py')) for name in ('runtime','assembly','parent','worker','site','controller','helper')}
    packet_refs={name+'-v1.py':value for name,value in refs.items() if name!='helper'}
    packet_refs['wrapper-v1.py']=refs['controller']
    for kind in ('preparation','parent-preparation','dispatch-preparation'):
        d=json.loads((HERE/(PREFIX+kind+'-v1.json')).read_text())
        d['source_sha256'].update(sources)
        d['source_sha256'].update(current['source_sha256'])
        d.update(source_count=len(d['source_sha256']),source_proof_passed=True,source_proof=proof_ref)
        if 'packet' in d:
            d['packet'].update(packet_refs)
        if kind=='preparation':
            private_ref=write(kind+'-v2.json',d)
        elif kind=='parent-preparation':
            d.update(private_assembly_preparation=private_ref,native_library_hash=bundle['native_library'],
                root_current_boot_authority_review=review_ref,authority_preparation=current_ref)
            parent_ref=write(kind+'-v2.json',d)
        else:
            d.update(private_preparation=private_ref,runtime_parent_preparation=parent_ref,helper=refs['helper'],wrapper=refs['controller'])
            dispatch_ref=write(kind+'-v2.json',d)
    bindings=write('current-bindings-v2.json',dict(schema='baseline32k_vllm_currentboot_bindings_v2',
        boot_id=boot,actor_authorized=False,source_proof_passed=True,identity_bundle=bundle_ref,
        model_bridge=bundle['model_bridge'],native_library=bundle['native_library'],interpreter=bundle['interpreter'],
        diagnostic=diag_ref,current_preparation=current_ref,current_review=review_ref,
        private_preparation=private_ref,parent_preparation=parent_ref,dispatch_preparation=dispatch_ref,
        control_templates=template_ref))
    held=json.loads((HERE/(PREFIX+'manifest-PREP-v1.json')).read_text())
    held.update(schema='baseline32k_vllm_native_M2_currentboot_MANIFEST_PREP_v2',
        status='HELD_FRESH_ROOT_ACTOR_AUTHORITY',private_preparation=private_ref,parent_preparation=parent_ref,
        dispatch_preparation=dispatch_ref,helper=refs['helper'],controller=refs['controller'],source_proof=proof_ref,
        source_inverse=ref(HERE/(PREFIX+'source-inverse-v2.json')),current_bindings=bindings,current_review=review_ref,
        current_model_identity=bundle['model_bridge'],current_native_library=bundle['native_library'],
        current_interpreter=bundle['interpreter'],source_sha256=d['source_sha256'])
    held['queue']['argv'][1]=refs['controller']['path']
    held_ref=write('manifest-PREP-v2.json',held)
    print(json.dumps(dict(status='HELD_FRESH_ROOT_ACTOR_AUTHORITY',manifest_preparation=held_ref,bindings=bindings,no_AP_issued=True)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-source',action='store_true')
    parser.add_argument('--bind-identity',type=Path)
    parser.add_argument('--current-review',type=Path)
    args=parser.parse_args()
    if args.prepare_source:
        require(args.bind_identity is None and args.current_review is None,'Source preparation only')
        create_sources()
    elif args.bind_identity:
        require(args.current_review is not None,'Separate root currentboot review required')
        bind_identity(args.bind_identity,args.current_review)
    else:
        require(args.current_review is None,'Default off')
        print('DEFAULT_OFF_APPEND_ONLY_CURRENTBOOT_PREPARATION')
