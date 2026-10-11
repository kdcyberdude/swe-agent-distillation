"""Focused graph2 pure-constructor proof; all authority/owner I/O is RAM-only."""
import ast,copy,hashlib,json,os,resource,sys,time
from pathlib import Path
from types import ModuleType,SimpleNamespace as NS
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='e2b-grpo-native-M2-graph-assembly-resume-20261011-';G='e2b-grpo-native-M2-graph-prep-resume-20261011-'
PINS={};READ=0;GATES=[];NEG=[]
def raw(path):
    global READ
    path=Path(path);info=path.stat();assert path.is_relative_to(H) and path==path.resolve() and 0<info.st_size<=2**21
    b=path.read_bytes();READ+=len(b);assert READ<=64*2**20
    PINS[str(path)]=dict(path=str(path),bytes=len(b),sha256=hashlib.sha256(b).hexdigest());return b
def load(path):
    m=ModuleType('_graph2_source');m.__file__=str(path);exec(compile(raw(path),str(path),'exec'),vars(m));return m
def gate(name,value):assert value,name;GATES.append(name)
def reject(name,fn):
    try:fn()
    except ValueError:NEG.append(name);return
    raise AssertionError(name)
def ref(path):raw(path);return PINS[str(path)]

def fixture(module,prep,prep_ref):
    ns=module.namespace();native=ns['original_namespace']()
    original=json.loads(raw(Path(prep['retained_original_packet']['path'])))
    boot='SOURCE_PROOF_ONLY_BOOT';stamp=10**15
    model=dict(path=original['checkpoint_identity']['path'],bytes=original['checkpoint_identity']['bytes'],
        sha256=original['full_checkpoint_sha256'],header_sha256=original['checkpoint_identity']['header_sha256'],stat=original['checkpoint_identity']['stat'])
    adapter=dict(path=original['initial_adapter']['path'],sha256=original['identity']['adapter_sha256'],stat=[1,2,3,4])
    identity=dict(schema='e2b_root_currentboot_checkpoint_adapter_full_identity_v1',passed=True,fd_and_path_stats_unchanged=True,boot_id=boot,model=model,adapter=adapter)
    interp=dict(path=native['INTERPRETER'],realpath='/RAM/exact-interpreter',stat=[1,2,3,4],identity_receipt=native['INTERPRETER_IDENTITY'])
    interpreter=dict(schema='root_currentboot_interpreter_full_identity_v1',passed=True,path=interp['path'],realpath=interp['realpath'],stat=interp['stat'],boot_id=boot,FD_path_stat_unchanged=True,sha256='a'*64)
    diagnostic=dict(path=str(H/(P+'RAM-diagnostic.json')),bytes=100,sha256='b'*64)
    dispatch=dict(schema='e2b_private_expand_fresh_root_dispatch_v1',root_authorized_once=True,boot_id=boot,observed_monotonic_ns=stamp,
        GPU0_UUID=native['UUID'],identity_receipt=native['IDENTITY'],header_authority=native['IDENTITY'],model_stat=model['stat'],adapter_stat=adapter['stat'],
        queue_snapshot=dict(availability={str(i):['free',False] for i in range(6)},running=[],pending=[],orphaned_jobs=[],paused=False,sensing_error=None),
        owner_snapshot=dict(gpus=[dict(index=0,uuid=native['UUID'],owners=[])]),allowed_external_owners=[],process_identities={},compute_snapshot=dict(rows=[]),
        interpreter=interp,port=dict(host='127.0.0.1',port=18080,available=True),disk_headroom_bytes=4*2**30,no_service_started=True,
        lease_admission=dict(GPU0_UUID=native['UUID'],queue_acquires_original_leases=True,worker_inherited_lease_FD_guard_retained=True,
            queue_provider=dict(path=str(ROOT/'benchmarks/training_perf/gpu_queue.py'),sha256=prep['source_sha256'][str(ROOT/'benchmarks/training_perf/gpu_queue.py')]),
            actor_provider=dict(path=str(H/'e2b_actor_density_v1.py'),sha256=prep['source_sha256'][str(H/'e2b_actor_density_v1.py')])),
        request_schedule='serial',diagnostic_prerequisite=diagnostic)
    context=dict(boot_id=boot,monotonic_ns=stamp+1,model_stat=model['stat'],adapter_stat=adapter['stat'],interpreter_realpath=interp['realpath'],interpreter_stat=interp['stat'],
        source_sha256=prep['source_sha256'],diagnostic_qualification=dict(RAM_only='exact unchanged gate call sentinel'),diagnostic_readout=dict(RAM_only='gate input'))
    review_ref=dict(path=str(H/(P+'RAM-actor-review.json')),bytes=100,sha256='c'*64)
    review=dict(source_review_passed=True,blockers=[],preparation=prep_ref,reviewed_source_sha256=prep['source_sha256'])
    refs={k:dict(path=str(H/(P+'RAM-'+k+'.json')),bytes=100,sha256='d'*64) for k in ('decision','cost','dispatch')}
    return ns,[prep,review,identity,original,dispatch,interpreter,context,refs,prep_ref,review_ref]

def main():
    started=time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    physical=dict(bytes=0,opens=0,max_file_bytes=0)
    def audit(event,args):
        if event!='open' or not isinstance(args[0],(str,bytes)):return
        path=Path(os.fsdecode(args[0]));mode=args[1]
        if not path.is_absolute():path=Path.cwd()/path
        if not path.is_relative_to(ROOT):return
        if mode is not None and any(flag in mode for flag in ('w','a','+','x')):
            assert path==H/(P+'proof-v1.json');return
        assert path.is_relative_to(H) and path.suffix in ('.py','.json','.md')
        size=path.stat().st_size;assert 0<size<=2**21
        physical['bytes']+=size;physical['opens']+=1;physical['max_file_bytes']=max(physical['max_file_bytes'],size);assert physical['bytes']<=64*2**20
    sys.addaudithook(audit)
    module=load(H/(P+'assemble-v1.py'));code,before,seams=module.source();compile(code,'actual-generated-graph2-assembly','exec')
    gate('whole generated eager authority inverse except explicit graph2 and fresh identities',len(seams)==13)
    old=module.original().original()
    native=ast.parse(raw(H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-assemble-v1.py'))
    candidate=ast.parse(raw(H/(P+'assemble-v1.py')))
    a=next(n for n in native.body if isinstance(n,ast.FunctionDef) and n.name=='passive_template')
    b=next(n for n in candidate.body if isinstance(n,ast.FunctionDef) and n.name=='passive_template')
    gate('unchanged passive diagnostic and schedule template body',ast.dump(a,include_attributes=False)==ast.dump(b,include_attributes=False))
    path=H/(G+'preparation-v1.json');prep=json.loads(raw(path));prep_ref=ref(path)
    assert prep['source_count']==173 and prep['graph_configuration']==module.GRAPH_CONFIG
    calls=[]
    def diagnostic(q,r,w):
        assert q.get('RAM_only') and w.get('RAM_only') and r['path']==str(H/(P+'RAM-diagnostic.json'));calls.append('unchanged_diagnostic_gate')
    # The unchanged numerical/diagnostic predicate is deliberately not re-evaluated here.
    module.controller=lambda:NS(diagnostic_gate=diagnostic)
    ns,args=fixture(module,prep,prep_ref)
    ns['OUTPUTS'].clear();ns['OUTPUTS'].update(module.output_paths('serial'))
    products=ns['construct'](*args)
    gate('actual complete pure constructor admits exact graph2 worker/configuration',products['plan']['graph_configuration']==module.GRAPH_CONFIG and products['manifest']['command'][1]==str(H/(G+'worker-v1.py')) and calls==['unchanged_diagnostic_gate'])
    gate('native original objective and packet inverse retained',products['packet']['initial_adapter']==args[3]['initial_adapter'] and products['plan']['native_M2_operands']==prep['operands'] and products['plan']['budget']==prep['root_plan_skeleton']['budget'])
    gate('actor source map remains exactly graph PREP173 plus self',products['plan']['source_sha256']=={**prep['source_sha256'],prep_ref['path']:prep_ref['sha256']})
    old_ns=module.original().namespace();old_ns['_passive_template']=module.passive_template
    reject('original eager constructor rejects graph2 configuration',lambda:old_ns['construct'](*args))
    for field,value in [('graph_configuration',None),('graph_configuration',{**module.GRAPH_CONFIG,'cudagraph_capture_sizes':[1]}),('graph_configuration',{**module.GRAPH_CONFIG,'mode':1}),('execution_cohort','native_eager_passive')]:
        changed=copy.deepcopy(args);changed[0]['root_plan_skeleton'][field]=value
        reject('changed graph cohort '+str(value),lambda changed=changed:ns['construct'](*changed))
    for schedule in ['serial','concurrent']:
        changed=copy.deepcopy(args);changed[4]['request_schedule']=schedule
        ns['OUTPUTS'].clear();ns['OUTPUTS'].update(module.output_paths(schedule));result=ns['construct'](*changed)
        gate('separate exact '+schedule+' graph2 output/label',result['manifest']['label']=='e2b_grpo_original_K6_native_graph2_'+schedule+'_resume_20261011_gpu0_v1' and result['manifest']['command'][4]==module.output_paths(schedule)['plan'])
    gate('serial and concurrent output paths disjoint',set(module.output_paths('serial').values()).isdisjoint(module.output_paths('concurrent').values()))
    reject('unknown schedule',lambda:module.output_paths('other'))
    bad=copy.deepcopy(products);bad['manifest']['command'][1]=str(H/(G+'worker-v0.py'));reject('unknown worker',lambda:module.worker_binding(bad))
    # Confirm the existing eager cohort still succeeds with its own unchanged PREP.
    base=module.original();base_path=H/'e2b-grpo-native-M2-deferred-observer-prep-resume-20261011-preparation-v2.json'
    baseline=json.loads(raw(base_path));base_ns,base_args=fixture(module,baseline,ref(base_path))
    eager=base.namespace();eager['_passive_template']=module.passive_template
    result=eager['construct'](*base_args)
    gate('frozen original eager constructor still admits original eager cohort',result['plan']['graph_configuration'] is None and result['manifest']['command'][1].endswith('worker-v2.py'))
    previous=sys.argv;sys.argv=['default-off-source-proof']
    try:exec(compile(raw(H/(P+'assemble-v1.py')),str(H/(P+'assemble-v1.py')),'exec'),dict(__name__='__main__',__file__=str(H/(P+'assemble-v1.py')),print=lambda *a,**k:None))
    finally:sys.argv=previous
    gate('physical default-off entry no framework or runtime actions','torch' not in sys.modules and 'vllm' not in sys.modules)
    out=dict(schema='e2b_native_M2_graph2_root_assembly_source_proof_v1',passed=True,source_review_passed=True,blockers=[],gates=GATES,negatives=NEG,source_pins=PINS,
        collaborator_scope='Pure original constructor executed with explicitly synthetic root identity/owner/lease/source-map descriptors. Unchanged diagnostic_gate is a strict input/call sentinel; its original body and graph controller are unchanged and remain a required real root gate. No full source rehash, real identity/owner sensing or authority issuance is claimed.',
        qualifications=dict(actual_root_admission=False,actual_graph_replay=False,numerical=False,actor_gain=False,whole_cycle=False),
        resource=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',explicit_ref_read_bytes=READ,all_project_source_metadata_reads=physical,wall_seconds=time.monotonic()-started,max_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    p=H/(P+'proof-v1.json');assert not p.exists();p.write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print(json.dumps(dict(passed=True,gates=len(GATES),negatives=len(NEG),resource=out['resource'])))
if __name__=='__main__':main()
