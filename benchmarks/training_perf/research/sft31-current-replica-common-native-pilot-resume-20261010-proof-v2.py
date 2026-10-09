"""Bounded stdlib source/contract fakes; no runtime eligibility or tensor reads."""
import ast
import copy
import hashlib
import io
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from types import SimpleNamespace

resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
began=time.monotonic()
H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-replica-common-native-pilot-resume-20261010-'
OLD='sft31-current-raw-resident-retained-numerics-resume-20261009-'
read_bytes=0
def text(path):
    global read_bytes
    data=Path(path).read_bytes();read_bytes+=len(data)
    assert read_bytes<16*2**20
    return data.decode()
def read(path):return json.loads(text(path))
def digest(value):return hashlib.sha256(value.encode()).hexdigest()
def node(source,name):return next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name==name)
def lines(source,n):return '\n'.join(source.splitlines()[n.lineno-1:n.end_lineno])
checks=[]
def check(name,condition):
    assert condition,name
    checks.append(name)
oldw=text(H/(OLD+'common-native-worker-v2.py'));oldc=text(H/(OLD+'common-native-controller-v2.py'))
w=text(H/(P+'worker-v2.py'));c=text(H/(P+'controller-v2.py'));prep=read(H/(P+'preparation-v2.json'))

inverse=w[:w.index('def pinned_json')]+oldw[oldw.index('def admission'):oldw.index('def queued_leases')]+w[w.index('def queued_leases'):]
inverse=inverse.replace(P,OLD).replace("PREFIX+'preparation-v2.json'","PREFIX+'common-native-preparation-v2.json'").replace("PREFIX+'admitted-plan-v2.json'","PREFIX+'common-native-admitted-plan-v2.json'")
inverse=inverse.replace('    primary=None\n','',1).replace('        primary=error\n','',1)
start=inverse.index('    finally:\n        cleanup_errors=[]');end=inverse.index('\n\ndef main():',start)
oldstart=oldw.index('    finally:\n        parameters.clear()');oldend=oldw.index('\n\ndef main():',oldstart)
inverse=inverse[:start]+oldw[oldstart:oldend]+inverse[end:]
check('whole worker inverse: namespace, provenance admission and primary-preserving cleanup only',inverse==oldw)
inverse=c.replace(P,OLD).replace("PREFIX+'preparation-v2.json'","PREFIX+'common-native-preparation-v2.json'").replace("PREFIX+'admitted-plan-v2.json'","PREFIX+'common-native-admitted-plan-v2.json'").replace("PREFIX+'worker-v2.py'","PREFIX+'common-native-worker-v2.py'")
inverse=inverse.replace('    primary=None\n','',1)
start=inverse.index('    except BaseException as error:\n        primary=error');end=inverse.index('\n\ndef main():',start)
oldstart=oldc.index('    finally:\n        if process is not None:');oldend=oldc.index('\n\ndef main():',oldstart)
inverse=inverse[:start]+oldc[oldstart:oldend]+inverse[end:]
check('whole controller inverse: exact worker/plan namespace and guarded lifetime cleanup only',inverse==oldc)
check('original child lease witness body unchanged',lines(w,node(w,'queued_leases'))==lines(oldw,node(oldw,'queued_leases')))
check('original checkpoint conditioning unchanged',lines(c,node(c,'condition_checkpoint'))==lines(oldc,node(oldc,'condition_checkpoint')))
for name in ('worker','controller'):
    result=subprocess.run([sys.executable,str(H/(P+name+'-v2.py'))],capture_output=True,text=True,timeout=5)
    check(name+' actual default-off no-framework response',result.returncode==0 and json.loads(result.stdout)=={'default_off':True,'framework_imports':0,'GPU_calls':0})

# Execute the actual admission functions against explicitly synthetic future metadata.
# Hash/stat fakes isolate predicate coverage; no real future receipt/terminal is asserted.
default=read(prep['current_default_integrity']['path']);reference=read(prep['current_default_result']['path'])
store={};sizes={};hashes=dict(prep['source_sha256']);stats={}
def put(path,data):
    body=json.dumps(data,sort_keys=True);store[path]=data;sizes[path]=len(body.encode());hashes[path]=digest(body)
    return {'path':path,'bytes':sizes[path],'sha256':hashes[path]}
put(prep['current_default_integrity']['path'],default);put(prep['current_default_result']['path'],reference)
for item in (prep['current_default_integrity'],prep['current_default_result']):
    sizes[item['path']]=item['bytes'];hashes[item['path']]=item['sha256']
AP=H/(P+'admitted-plan-v2.json');PREP=H/(P+'preparation-v2.json')
training_path=str(H/'synthetic-original6-AP.json');MF_path=str(H/'synthetic-original6-MF.json')
job=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/prep['candidate_prerequisites']['job_label'];out=job/'worker/candidate'
training={'job_label':prep['candidate_prerequisites']['job_label'],'endpoint_updates':{'candidate':6},'default_off':False,'dispatch_allowed':True,
          'GPU_UUIDs':prep['GPU_UUIDs'],'checkpoint_identity':prep['checkpoint_identity'],
          'worker_arguments_by_arm':prep['candidate_prerequisites']['worker_arguments_by_arm'],'source_sha256':{'synthetic-source':'1'*64}}
train_pin=put(training_path,training)
command=['python','synthetic-entry','--run','--plan',training_path,'--output','{output}']
mf={'label':training['job_label'],'gpus':list(range(6)),'command':command,'source_sha256':{**training['source_sha256'],training_path:train_pin['sha256']}}
mf_pin=put(MF_path,mf)
receipt={'label':training['job_label'],'gpus':list(range(6)),'exit_code':0,'timed_out':False,'reason':'completed',
         'command':[x.replace('{output}',str(job/'worker')) for x in command]}
receipt_pin=put(str(job/'receipt.json'),receipt);result_pin=put(str(out/'result.json'),copy.deepcopy(reference))
closure={'schema':'root_actual_replica_original6_runtime_closure_v1','status':'CLOSED_REPLICA32_RAW_ORIGINAL6_RUNTIME_AND_TERMINALS_FINITE_ALL_QUALIFICATION_HELD',
         'closure_passed':True,'actual_CUDA_fixture_eligible':True,'qualification':{'numerical':False,'pilot':False,'performance':False},
         'gates':dict.fromkeys(prep['candidate_prerequisites']['required_closure_gates'],True),
         'AP':train_pin,'MF':mf_pin,'outer_receipt':receipt_pin,'result':result_pin}
closure_pin=put(prep['candidate_prerequisites']['closed_readout_path'],closure)
candidate=copy.deepcopy(default);candidate['terminal']={**default['terminal'],'path':str(out/'adapters.full.safetensors'),'sha256':'2'*64}
candidate['stat']=[1,2,candidate['terminal']['bytes'],3];candidate['runtime_closure']=closure_pin
integrity_pin=put(prep['candidate_prerequisites']['terminal_integrity_path'],candidate)
stats[default['terminal']['path']]=default['stat'];stats[candidate['terminal']['path']]=candidate['stat']
root_review={'path':str(H/'synthetic-pilot-source-review.json'),'sha256':'3'*64};hashes[root_review['path']]=root_review['sha256']
put(str(PREP),prep)
plan={**copy.deepcopy(prep),'default_off':False,'dispatch_allowed':True,'root_source_admission':root_review,
      'root_pilot_admission':{'candidate_closure':closure_pin,'candidate_integrity':integrity_pin}}
plan['source_sha256']={**prep['source_sha256'],str(PREP):hashes[str(PREP)],root_review['path']:root_review['sha256'],
                      **{v['path']:v['sha256'] for v in (closure_pin,integrity_pin,train_pin,mf_pin,receipt_pin,result_pin)}}
put(str(AP),plan)
class FakePath:
    def __init__(self,value):self.value=Path(str(value))
    def __str__(self):return str(self.value)
    def resolve(self):return self.value.resolve()
    def is_file(self):return str(self.value) in store or str(self.value) in stats
    @property
    def parent(self):return self.value.parent
    def stat(self):
        v=stats.get(str(self.value),[0,0,sizes[str(self.value)] if str(self.value) in sizes else 0,0])
        return SimpleNamespace(st_dev=v[0],st_ino=v[1],st_size=v[2],st_mtime_ns=v[3])
ns={'Path':FakePath,'ROOT':ROOT,'PREP':PREP,'AP':AP,'read':lambda path:store[str(path)],'sha':lambda path:hashes[str(path)]}
functions=[node(w,name) for name in ('require','pinned_json','terminal_integrity','completed_trajectory','admission')]
exec(compile(ast.Module(body=functions,type_ignores=[]),'<actual-admission-synthetic-metadata>','exec'),ns)
check('actual admission positive with synthetic complete immutable closure',ns['admission'](AP)['terminal_adapters']['candidate']==candidate['terminal'])
base=copy.deepcopy(store)
def reject(name,change):
    store.clear();store.update(copy.deepcopy(base));change()
    try:ns['admission'](AP)
    except (ValueError,KeyError,TypeError,AttributeError):checks.append(name)
    else:raise AssertionError(name+' accepted')
reject('missing future candidate closure rejected',lambda:store.pop(closure_pin['path']))
reject('missing fresh integrity rejected',lambda:store.pop(integrity_pin['path']))
reject('wrong candidate terminal path rejected',lambda:store[integrity_pin['path']]['terminal'].update(path='/wrong/terminal'))
reject('C1 actual outer receipt rejected',lambda:store[receipt_pin['path']].update(exit_code=1))
reject('wrong admitted candidate cohort rejected',lambda:store[training_path].update(job_label='unrelated'))
reject('extra manifest-only pin rejected',lambda:store[MF_path]['source_sha256'].update(extra='f'*64))
reject('cleanup/source closure failure rejected',lambda:store[closure_pin['path']]['gates'].update(all_rank_replica_counts_False5_and_registry_cleanup=False))
reject('missing sixth update rejected',lambda:store[result_pin['path']]['aggregate'].pop())
reject('wrong original local batch rejected',lambda:store[result_pin['path']]['per_rank'][0]['rows'][2].update(batch_sha256='4'*64))
reject('wrong common initial adapter rejected',lambda:store[result_pin['path']]['per_rank'][0].update(initial_adapter_sha256='4'*64))
reject('nonfinite full220 terminal rejected',lambda:next(iter(store[integrity_pin['path']]['tensors'].values())).update(finite=False))
reject('wrong BF16 terminal geometry rejected',lambda:next(iter(store[integrity_pin['path']]['tensors'].values())).update(dtype='F32'))
reject('altered .01 quality policy rejected',lambda:store[str(AP)]['quality_policy'].update(margin_nats_per_token=.02))
reject('unknown candidate cannot be inserted outside provenance block',lambda:store[str(AP)]['terminal_adapters'].update(candidate=candidate['terminal']))
store.clear();store.update(base)

# Execute each actual finally suite in a tiny function, with no imports/frameworks.
def cleanup_fake(source,function,failures=(),primary_failure=False):
    target=node(source,function);suite=next(n for n in reversed(target.body) if isinstance(n,ast.Try)).finalbody
    calls=[]
    def action(name,value=None):
        calls.append(name)
        if name in failures:raise OSError(name+'_secondary')
        return value
    lifetime=SimpleNamespace(stop_rank_groups=lambda *a:action('rank_groups'),stop=lambda *a:action('child'))
    cuda=SimpleNamespace(synchronize=lambda:action('sync'),empty_cache=lambda:action('empty'),memory_allocated=lambda rank:action('allocated',0))
    torch=SimpleNamespace(_C=SimpleNamespace(_cuda_clearCublasWorkspaces=lambda:action('workspace')),cuda=cuda)
    dist=SimpleNamespace(is_initialized=lambda:True,destroy_process_group=lambda:action('process_group'))
    n={'parameters':{},'parameter':None,'target':None,'local':None,'host':None,'prepared':None,'policy':None,'selected':None,
       'gc':SimpleNamespace(collect=lambda:action('gc')),'native':SimpleNamespace(clear_native_marlin_caches=lambda:action('native_cache')),
       'torch':torch,'dist':dist,'rank':0,'initial_allocated':0,'output':Path('/synthetic'),
       'result':{'status':'COMPLETE'},'require':ns['require'],'write':lambda *a:action('write'),
       'sys':SimpleNamespace(stderr=io.StringIO()),'json':json,'lifetime':lifetime,'process':SimpleNamespace(pid=1),'active':True,'config':True}
    scaffold=ast.parse("def exercise():\n    primary=None\n    try:\n        if primary_failure:raise ValueError('scoring_primary')\n    except BaseException as error:\n        primary=error\n        raise\n    finally:\n        pass\n")
    scaffold.body[0].body[-1].finalbody=copy.deepcopy(suite);ast.fix_missing_locations(scaffold);n['primary_failure']=primary_failure
    exec(compile(scaffold,'<actual-cleanup-suite>','exec'),n)
    caught=None
    try:n['exercise']()
    except BaseException as e:caught=e
    return caught,calls
for stage in ('workspace','native_cache','process_group','sync','empty','allocated','write'):
    error,calls=cleanup_fake(w,'run',(stage,),True)
    check('scoring primary preserved after '+stage+' secondary',isinstance(error,ValueError) and str(error)=='scoring_primary' and any(stage in x for x in error.__notes__) and 'empty' in calls and 'write' in calls)
error,calls=cleanup_fake(w,'run',('workspace',),False)
check('scorer cleanup-only C1 remains',isinstance(error,OSError) and 'workspace' in str(error))
error,calls=cleanup_fake(w,'run',(),False)
check('successful scorer cleanup keeps original operations/order',error is None and calls==['gc','native_cache','process_group','workspace','sync','empty','allocated','write'])
for primary in (True,False):
    error,calls=cleanup_fake(c,'controller',('rank_groups',),primary)
    check('controller independent stops preserve '+('primary' if primary else 'cleanup-only C1'),
          calls==['rank_groups','child'] and isinstance(error,ValueError if primary else OSError))
error,calls=cleanup_fake(c,'controller',('rank_groups','child'),False)
check('controller cleanup-only secondary remains in exception notes',isinstance(error,OSError) and any('child_secondary' in x for x in error.__notes__))

proof={'schema':'replica_common_native_pilot_source_proof_v2','status':'SOURCE_PREDICATES_INVERSES_AND_TINY_CLEANUP_FAKES_PASS_ACTUAL_GPU_HELD',
       'checks':checks,'check_count':len(checks),'wall_seconds':time.monotonic()-began,'source_metadata_bytes_read':read_bytes,
       'cost':{'CPU':45,'math_threads':1,'AS_bytes':512*2**20,'wall_limit_seconds':90,'metadata_limit_bytes':16*2**20},
       'source_pins':{str(H/(P+'worker-v2.py')):digest(w),str(H/(P+'controller-v2.py')):digest(c),
                      str(PREP):digest(text(PREP)),str(Path(__file__).resolve()):digest(text(Path(__file__).resolve()))},
       'scope':'Real source AST and actual default-off subprocesses; future provenance positive/negative cases use synthetic metadata/hash/stat interfaces. Cleanup executes actual finally AST with scalar fake dependencies. No actual future admission, model, tensor, CUDA, payload hash, NLL or GPU execution.',
       'framework_imports':0,'GPU_calls':0,'tensor_payload_bytes_read':0,'qualification':prep['qualification'],
       'future_candidate_terminal':None,'known_dependency':'Root actual completed original6 closure plus fresh candidate integrity and independent source review required before actual worker.admission/AP/MF/queue.'}
(H/(P+'proof-v2.json')).write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps({'checks':len(checks),'source_metadata_bytes':read_bytes,'seconds':time.monotonic()-began,'GPU_calls':0}))
