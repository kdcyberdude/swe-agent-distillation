"""Stdlib-only source inverses and tiny synthetic metadata/decision checks."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time

resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
began=time.monotonic();H=Path(__file__).resolve().parent;ROOT=H.parents[2]
P='sft31-current-replica-common-native-pilot-resume-20261010-'
OLD='sft31-current-raw-resident-retained-numerics-resume-20261009-common-native-'
READ=0;checks=[]
def source(path):
    global READ
    data=Path(path).read_bytes();READ+=len(data);assert READ<16*2**20
    return data.decode()
def document(path):return json.loads(source(path))
def digest(text):return hashlib.sha256(text.encode()).hexdigest()
def n(source,name):return next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef) and x.name==name)
def text_node(source,name):
    x=n(source,name);return '\n'.join(source.splitlines()[x.lineno-1:x.end_lineno])
def check(name,test):assert test,name;checks.append(name)
old=source(H/(OLD+'pilot-reader-v1.py'));new=source(H/(P+'pilot-reader-v2.py'))
prep=document(H/(P+'pilot-reader-preparation-v2.json'));scorer=document(H/(P+'preparation-v2.json'))

# Every edit is inverted to the immutable previous reader. analyze's scoring,
# aggregate/lease/copy/boot/resource/bootstrap machinery stays exact.
a=text_node(new,'analyze');b=text_node(old,'analyze')
old_gate=b[b.index('    require(admitted'):b.index('    jobdir=')]
new_gate=a[a.index('    require(admitted'):a.index('    jobdir=')]
inverse=a.replace(new_gate,old_gate,1).replace("receipt=pinned(prep['scorer_outer_receipt'])","receipt=read(jobdir/'receipt.json')")
old_provenance=b[b.index("    numeric=pinned"):b.index("    outer=read")]
inverse=inverse.replace('    plan=terminal_provenance(plan)\n',old_provenance,1)
inverse=inverse.replace("outer=pinned(prep['scorer_controller_result'])","outer=read(jobdir/'worker/result.json')")
new_geometry="        require(contract==plan['terminal_geometry'] and all(set(mapping)==set(contract) and all(mapping[name]['global_shape']==contract[name] for name in contract) for mapping in maps),'Exact expected220 global logical adapter geometry on all ranks')"
old_geometry="        require(all(set(mapping)==set(contract) and all(mapping[name]['global_shape']==contract[name] for name in contract) for mapping in maps),'Same220 global logical adapter geometry on all ranks')"
inverse=inverse.replace(new_geometry,old_geometry,1)
inverse=inverse.replace("'original_training_state_join':plan['root_pilot_admission']['candidate_closure'],\n            'candidate_terminal_integrity':plan['root_pilot_admission']['candidate_integrity'],\n            'current_default_terminal_integrity':plan['current_default_integrity']",
                        "'original_training_state_join':numeric['closed_readout'],\n            'retained_numeric_diagnostic':plan['retained_diagnostic']",1)
check('analyze whole-body inverse: actual admission/provenance and exact geometry guards only',inverse==b)
whole=new.replace(a,inverse,1)
whole=whole[:whole.index('def terminal_provenance')]+whole[whole.index('def analyze'):]
whole=whole[:whole.index('def small_text')]+old[old.index('def sha'):old.index('def pinned')]+whole[whole.index('def pinned'):]
whole=whole.replace('tree=ast.parse(small_text(source))','tree=ast.parse(Path(source).read_text())')
whole=whole.replace(text_node(whole,'main'),text_node(old,'main'),1)
whole=whole.replace("EVIDENCE={};READ_BYTES=0\nAP=HERE/(PREFIX+'pilot-reader-root-CPU-admission-v2.json')",'EVIDENCE={}')
whole=whole.replace(P,OLD).replace("PREFIX+'pilot-reader-preparation-v2.json'","PREFIX+'pilot-preparation-v1.json'")
check('whole reader inverse includes explicit namespace, metadata budget and CPU admission main seams',whole==old)
for name in ('require','pinned','decision'):
    check('original '+name+' function exact',text_node(new,name)==text_node(old,name))
result=subprocess.run([sys.executable,str(H/(P+'pilot-reader-v2.py'))],capture_output=True,text=True,timeout=5)
check('actual default-off no-framework response',result.returncode==0 and json.loads(result.stdout)=={'default_off':True,'framework_imports':0,'GPU_calls':0})
check('all future scorer pins remain unknown and held',all(prep[key] is None for key in prep['future_binding_paths'])
      and prep['default_off'] is True and prep['dispatch_allowed'] is False and prep['GPU_ready'] is False)

# Actual terminal-provenance AST with explicitly synthetic future gate metadata.
default=document(scorer['current_default_integrity']['path']);plan=copy.deepcopy(scorer)
closure={'schema':'root_actual_replica_original6_runtime_closure_v1',
         'status':'CLOSED_REPLICA32_RAW_ORIGINAL6_RUNTIME_AND_TERMINALS_FINITE_ALL_QUALIFICATION_HELD',
         'closure_passed':True,'actual_CUDA_fixture_eligible':True,'qualification':{'numerical':False,'pilot':False},
         'gates':dict.fromkeys(plan['candidate_prerequisites']['required_closure_gates'],True)}
root=ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['candidate_prerequisites']['job_label']
closure['result']={'path':str(root/'worker/candidate/result.json'),'bytes':1,'sha256':'0'*64}
closure['outer_receipt']={'path':str(root/'receipt.json'),'bytes':1,'sha256':'0'*64}
closed_pin={'path':plan['candidate_prerequisites']['closed_readout_path'],'bytes':1,'sha256':'0'*64}
integrity_pin={'path':plan['candidate_prerequisites']['terminal_integrity_path'],'bytes':1,'sha256':'0'*64}
candidate=copy.deepcopy(default);candidate['terminal']['path']=str(root/'worker/candidate/adapters.full.safetensors')
candidate['runtime_closure']=closed_pin
plan['root_pilot_admission']={'candidate_closure':closed_pin,'candidate_integrity':integrity_pin}
docs={closed_pin['path']:closure,integrity_pin['path']:candidate,plan['current_default_integrity']['path']:default}
scope={'ROOT':ROOT,'pinned':lambda item:docs[item['path']],'math':math}
exec(compile(ast.Module(body=[n(new,name) for name in ('require','terminal_provenance','decision')],type_ignores=[]),'<actual-predicate-synthetic-evidence>','exec'),scope)
check('actual new provenance predicate accepts complete synthetic join',scope['terminal_provenance'](plan)['terminal_adapters']['candidate']==candidate['terminal'])
base=copy.deepcopy(docs)
def reject(name,change):
    docs.clear();docs.update(copy.deepcopy(base));change()
    try:scope['terminal_provenance'](plan)
    except (ValueError,KeyError,TypeError):checks.append(name)
    else:raise AssertionError(name+' accepted')
reject('missing six-update closure rejected',lambda:docs.pop(closed_pin['path']))
reject('failed Adam6/schedule closure rejected',lambda:docs[closed_pin['path']]['gates'].update(original_batches_and_warmup_reset_genuine_Adam6=False))
reject('wrong candidate source cohort rejected',lambda:docs[integrity_pin['path']]['terminal'].update(path='/unrelated/terminal'))
reject('old default terminal substitution rejected',lambda:docs[plan['current_default_integrity']['path']]['terminal'].update(path='/old/raw-control/terminal'))
reject('nonfinite candidate terminal rejected',lambda:next(iter(docs[integrity_pin['path']]['tensors'].values())).update(finite=False))
reject('wrong terminal dtype rejected',lambda:next(iter(docs[integrity_pin['path']]['tensors'].values())).update(dtype='F32'))
reject('inherited NLL rejected',lambda:docs[integrity_pin['path']].update(fresh_NLL=2.6))
reject('inherited candidate qualification rejected',lambda:docs[closed_pin['path']]['qualification'].update(pilot=True))
docs.clear();docs.update(base)
decision=scope['decision']
check('original .01 point AND upper95 supported case',decision({'nll':0},{'nll':.005},{'upper95_nats_per_token':.009})['fresh_pilot_training_quality_qualified'] is True)
check('point failure cannot be hidden by upper95',decision({'nll':0},{'nll':.02},{'upper95_nats_per_token':-.01})['status']=='PILOT_POINT_NONINFERIORITY_FAILED')
check('upper95 failure remains inconclusive',decision({'nll':0},{'nll':.005},{'upper95_nats_per_token':.011})['status']=='PILOT_INCONCLUSIVE_UPPER95_EXCEEDS_MARGIN')
try:decision({'nll':0},{'nll':float('nan')},{'upper95_nats_per_token':0})
except ValueError:checks.append('nonfinite pilot result rejected')
else:raise AssertionError('nonfinite accepted')

# Failure branch executes the actual analyze AST without NLL/bootstrap and
# without consulting filesystem artifacts that might later be produced.
class FakePath:
    def __init__(self,path):self.path=Path(str(path))
    def __truediv__(self,name):return FakePath(self.path/name)
    def __str__(self):return str(self.path)
    def exists(self):return False
job=Path(prep['job']);ap_pin={'path':prep['future_binding_paths']['scorer_AP'],'bytes':1,'sha256':'a'*64}
mf_pin={'path':prep['future_binding_paths']['scorer_manifest'],'bytes':1,'sha256':'b'*64}
admission_pin={'path':prep['future_binding_paths']['scorer_actual_admission'],'bytes':1,'sha256':'c'*64}
receipt_pin={'path':str(job/'receipt.json'),'bytes':1,'sha256':'d'*64}
synthetic_plan={**plan,'source_sha256':{'synthetic-source':'e'*64},'root_source_admission':{'path':'synthetic-review','sha256':'f'*64}}
registry={**synthetic_plan['source_sha256'],ap_pin['path']:ap_pin['sha256']}
command=['python','synthetic-controller','--run','--plan',ap_pin['path'],'--output','{output}']
concrete=[x.replace('{output}',str(job/'worker')) for x in command]
manifest={'command':command,'source_sha256':registry}
queued={'command':command,'source_sha256':registry,'label':plan['job_label'],'kind':'diagnostic','diagnostic_timing':True,
        'gpus':list(range(6)),'cpu_threads':24,'worker_threads':4,'max_ram_gib':208,'timeout_seconds':720,'max_gpu_memory_mib':plan['budget']['GPU_memory_MiB']}
launch={'source_sha256':registry,'job_sha256':'1'*64,'command':concrete,'gpus':list(range(6)),
        'uuids':plan['GPU_UUIDs'],'environment':{'CUDA_VISIBLE_DEVICES':','.join(plan['GPU_UUIDs'])},'cores':list(range(24)),'started_utc':'synthetic-1'}
receipt={'command':concrete,'label':plan['job_label'],'finished_utc':'synthetic-2','wall_seconds':1,'exit_code':1,'timed_out':False,'reason':'synthetic_primary_failure'}
admitted={'status':'ACTUAL_FROZEN_V2_WORKER_AND_CONTROLLER_ADMISSION_FUNCTIONS_PASS','passed':True,'AP':ap_pin,'MF':mf_pin,
          'root_review':{'path':'synthetic-review','bytes':1,'sha256':'f'*64},'framework_GPU_calls':0}
fake_docs={ap_pin['path']:synthetic_plan,mf_pin['path']:manifest,admission_pin['path']:admitted,receipt_pin['path']:receipt,
           str(job/'job.json'):queued,str(job/'launch.json'):launch}
inputs={**prep,'scorer_AP':ap_pin,'scorer_manifest':mf_pin,'scorer_actual_admission':admission_pin,'scorer_outer_receipt':receipt_pin,'scorer_controller_result':None}
failure_scope={'Path':FakePath,'ROOT':ROOT,'pinned':lambda item:fake_docs[item['path']],
               'read':lambda path:fake_docs[str(path)],'sha':lambda path:'1'*64}
exec(compile(ast.Module(body=[n(new,name) for name in ('require','analyze')],type_ignores=[]),'<actual-analyze-C1-synthetic-metadata>','exec'),failure_scope)
result=failure_scope['analyze'](inputs)
check('actual C1 branch returns explicit failure with no result/NLL/bootstrap',result['status']=='UNQUALIFIED_CLOSED_SCORER_FAILURE'
      and result['fresh_pilot_training_quality_qualified'] is False and result['reason']=='synthetic_primary_failure')
admitted['passed']=False
try:failure_scope['analyze'](inputs)
except ValueError:checks.append('unearned actual admission rejected')
else:raise AssertionError('unearned admission accepted')
admitted['passed']=True;manifest['source_sha256']={}
try:failure_scope['analyze'](inputs)
except ValueError:checks.append('wrong actual MF source registry rejected')
else:raise AssertionError('wrong registry accepted')

proof={'schema':'current_default_replica_common_native_pilot_reader_source_proof_v2','status':'SOURCE_INVERSE_AND_TINY_METADATA_POLICY_GUARDS_PASS_ACTUAL_SCORER_HELD',
       'checks':checks,'check_count':len(checks),'wall_seconds':time.monotonic()-began,'source_metadata_bytes_read':READ,
       'source_pins':{str(H/(P+'pilot-reader-v2.py')):digest(new),str(H/(P+'pilot-reader-preparation-v2.json')):digest(source(H/(P+'pilot-reader-preparation-v2.json'))),
                      str(Path(__file__).resolve()):digest(source(Path(__file__).resolve()))},
       'framework_imports':0,'GPU_calls':0,'tensor_payload_bytes_read':0,'future_actual_scorer_C0':None,
       'scope':'Actual source AST inverses, unchanged original decision/aggregate/bootstrap selection and default-off subprocess. Tiny synthetic future metadata/hash/stat interfaces test guarded provenance and actual C1 branch. No actual future AP/MF/receipt/result or eligibility is fabricated; held preparation pins remain null.',
       'qualification_before_actual_scores':prep['qualification_before_actual_scores']}
proof['source_metadata_bytes_read']=READ;proof['wall_seconds']=time.monotonic()-began
(H/(P+'pilot-reader-proof-v2.json')).write_text(json.dumps(proof,indent=2)+'\n')
print(json.dumps({'checks':len(checks),'source_metadata_bytes':READ,'seconds':time.monotonic()-began,'GPU_calls':0}))
