"""Actual CPU selector/schedule/source-block regression; real token document is not reread."""
import ast
import copy
from fractions import Fraction
import hashlib
import inspect
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time
import types

H=Path(__file__).resolve().parent; P='sft31-current-hardware-aware-placement-resume-20261010-'
ENTRY=H/(P+'training-route-v1.py'); PREP=H/(P+'training-route-preparation-v1.json'); OUTPUT=H/(P+'training-route-proof-v1.json')
began=time.monotonic(); logical=0; checks=[]
resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(60)
assert os.sched_getaffinity(0)=={45} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))


def read(path):
    global logical
    data=path.read_bytes();logical+=len(data);assert len(data)<=4*2**20 and logical<=32*2**20
    return data


def module(path,data):
    m=types.ModuleType('frozen_placement_route_source_proof');m.__file__=str(path)
    exec(compile(data,str(path),'exec'),m.__dict__);return m


def ok(name,value): assert value,name;checks.append(name)
def reject(name,function):
    try:function()
    except ValueError:checks.append(name);return
    raise AssertionError(name)


class NoFramework:
    def find_spec(self,name,*_):
        if name.split('.')[0] in ('torch','numpy','triton','pynvml','transformers'):raise AssertionError('Framework forbidden in CPU route proof')


sys.meta_path.insert(0,NoFramework())
data=read(ENTRY);R=module(ENTRY,data);prep_data=read(PREP);plan=json.loads(prep_data)
for pin in plan['sources']:
    raw=read(Path(pin['path']));ok('pin:'+Path(pin['path']).name,len(raw)==pin['bytes'] and hashlib.sha256(raw).hexdigest()==pin['sha256'])
ok('no_runtime_admission_dispatch',plan['default_off'] and not plan['dispatch_allowed'] and not any(plan['qualification'].values()))
policy=R.load_policy();logical+=R.POLICY_BYTES;assert logical<=32*2**20
old_proof=json.loads(read(Path(plan['prior_onepass_proof']['path'])))
ok('represented_real_fixture_ledger_reused_without_document_read',old_proof['actual_document_passes']==1 and old_proof['actual_document_bytes']==1192865 and old_proof['policy']['sha256']==R.POLICY_SHA256 and policy['fixture']==plan['fixture'])
ok('real_policy_36_unique_instances_and_global_hashes',policy['distinct_instances']==36 and len({e['instance_id'] for b in policy['batches'] for e in b['examples']})==36 and all(len(b['unchanged_global_batch_sha256'])==64 for b in policy['batches']))
schedule_source=read(Path(plan['schedule_source']['path']));S=module(Path(plan['schedule_source']['path']),schedule_source)
source=read(Path(plan['selected_worker']['path'])).decode();changed=R.transform(source)
ok('actual_transform_whole_byte_inverse',R.inverse(changed)==source)
reject('actual_transform_reject_double_binding',lambda:R.transform(changed))
reject('actual_transform_reject_missing_later_batch_seam',lambda:R.transform(source.replace('for e in batch["examples"][rank::world]','for e in []')))
ast.parse(changed);ok('actual_transformed_training_source_compiles',True)

# Synthetic tokens isolate routing semantics; their hashes differ from actual IDs.
# Actual lengths/masks/instance IDs come from the previously pinned one-pass policy.
synthetic=copy.deepcopy(policy);document={'format':'sft_varying_batches_v1','batches':[]}
for b in synthetic['batches']:
    examples=[]
    for e in b['examples']:
        ids=[100000*b['batch_index']+10000*e['original_example_index']+i for i in range(e['input_tokens'])]
        example=dict(input_ids=ids,loss_start=e['loss_start'],target_tokens=e['target_tokens'],source={'instance_id':e['instance_id']})
        e['input_ids_sha256']=R.digest(ids);e['unchanged_example_sha256']=R.digest(example);examples.append(example)
    batch=dict(batch_index=b['batch_index'],examples=examples,global_input_tokens=b['global_input_tokens'],global_target_tokens=b['global_target_tokens'])
    b['unchanged_global_batch_sha256']=R.digest(batch);document['batches'].append(batch)
inspect.signature(S.BatchSchedule).bind(document);schedule=S.BatchSchedule(document)
ok('actual_real_BatchSchedule_signature_and_methods',inspect.signature(schedule.totals).bind(6) is not None and schedule.totals(6)==dict(global_input_tokens=58910,global_target_tokens=2365) and [schedule.index(i) for i in range(7)]==[0,0,1,2,3,4,5])
# Private loader spy changes only proof inputs; real load_policy remains pinned.
private=module(ENTRY,data);private.load_policy=lambda:synthetic
args=dict(model='31b',trajectory=True,world=6,uuids=[g['UUID'] for g in synthetic['GPUs']])
inspect.signature(private.prepare).bind(schedule,**args);placement=private.prepare(schedule,**args)
ok('actual_prepare_selector_orders_match_fixed_policy',list(map(list,placement.orders))==[b['order_by_rank'] for b in policy['batches']])
for badname,badargs in [('model',{**args,'model':'e2b'}),('world',{**args,'world':5}),('UUID',{**args,'uuids':list(reversed(args['uuids']))})]:
    reject('actual_prepare_reject_'+badname,lambda badargs=badargs:private.prepare(schedule,**badargs))
bad=copy.deepcopy(synthetic);bad['batches'][0]['order_by_rank']=[0,1,2,3,4,4];private.load_policy=lambda:bad
reject('actual_prepare_reject_duplicate_bijection',lambda:private.prepare(schedule,**args))
private.load_policy=lambda:synthetic
document['batches'][0]['examples'][0]['input_ids'][0]+=1
reject('actual_prepare_reject_changed_token_metadata',lambda:private.prepare(schedule,**args))
document['batches'][0]['examples'][0]['input_ids'][0]-=1
reject('actual_selector_reject_other_batch_object',lambda:placement.select(copy.deepcopy(document['batches'][0]),0))

# Execute the real transformed tensor-construction statements with CPU list spies.
tree=ast.parse(changed);main=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
start=next(i for i,n in enumerate(main.body) if isinstance(n,ast.Assign) and ast.unparse(n.targets[0])=='tensors')
block=main.body[start:start+3];ok('actual_tensor_block_contains_all_six_batches',len(block)==3 and isinstance(block[-1],ast.If))
class TorchSpy:
    def tensor(self,ids,*,device):return tuple(ids)
    def arange(self,start,end,*,device):return tuple(range(start,end))
for rank in range(6):
    examples=[document['batches'][0]['examples'][placement.orders[0][rank]]]
    inspect.signature(placement.select).bind(document['batches'][0],rank)
    scope=dict(torch=TorchSpy(),device='CPU_spy',examples=examples,varying=True,schedule=schedule,rank=rank,world=6,_placement=placement)
    exec(compile(ast.fix_missing_locations(ast.Module(body=block,type_ignores=[])),'actual_transformed_tensor_block','exec'),scope)
    for index,ts in enumerate(scope['batch_tensors']):
        e=document['batches'][index]['examples'][placement.orders[index][rank]]
        ok('actual_batch'+str(index)+'_rank'+str(rank)+'_ids_suffix',ts==[(tuple(e['input_ids']),tuple(range(e['loss_start'],len(e['input_ids']))))] and placement.select(document['batches'][index],rank)[0] is e)
for index,batch in enumerate(document['batches']):
    native={};placed={}
    for i,e in enumerate(batch['examples']):
        for p in range(e['loss_start'],len(e['input_ids'])):native[(i,p)]=Fraction(1,batch['global_target_tokens'])
    for rank in range(6):
        i=placement.orders[index][rank];e=placement.select(batch,rank)[0]
        for p in range(e['loss_start'],len(e['input_ids'])):placed[(i,p)]=Fraction(6,batch['global_target_tokens'])*Fraction(1,6)
    ok('actual_batch'+str(index)+'_exact_global_symbolic_objective',native==placed and len(placed)==batch['global_target_tokens'])
ok('actual_source_loss_reset_optimizer_unchanged',all(x in changed for x in ('loss = -logprobs.sum() * world / data["global_target_tokens"]','reset = not args.trajectory or repetition <= 1','optimizer = torch.optim.AdamW(parameters, lr=1e-5)','optimizer.step()')))
ok('actual_truthful_new_assignment_and_reduction_cohort','"assignment": "hardware_aware_fixed_policy"' in changed and '"numerical_cohort": _placement_route.COHORT' in changed)
result=dict(status='CPU_ONLY_PLACEMENT_TRAINING_ROUTE_FUNCTIONAL_SOURCE_PROOF_PASS_GPU_BINDING_HELD',checks=checks,check_count=len(checks),
    module=plan['route'],preparation={'path':str(PREP),'bytes':len(prep_data),'sha256':hashlib.sha256(prep_data).hexdigest()},
    transformed_selected_source_sha256=hashlib.sha256(changed.encode()).hexdigest(),logical_source_metadata_bytes=logical,CPU_seconds=time.monotonic()-began,
    actual_token_document_reads=0,retained_tensor_payload_bytes_read=0,framework_GPU_calls=0,training_workers=0,AP_MF_dispatches=0,qualification=plan['qualification'],
    proof_scope='Real fixed policy/one-pass ledger reused; real CPU BatchSchedule, actual prepare/select signatures and actual transformed tensor block on synthetic token lists with retained lengths/masks. No new evaluation of real token values, GPU reductions, fit, training binding or speed.')
body=json.dumps(result,indent=2,allow_nan=False)+'\n';assert len(body.encode())<2**20;OUTPUT.write_text(body);signal.alarm(0)
print(json.dumps({'status':result['status'],'checks':len(checks),'bytes':logical,'seconds':result['CPU_seconds'],'proof_sha256':hashlib.sha256(body.encode()).hexdigest()}))
