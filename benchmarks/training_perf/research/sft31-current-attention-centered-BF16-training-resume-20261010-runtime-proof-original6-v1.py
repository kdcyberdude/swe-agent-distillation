"""Focused stdlib actual-small-metadata and negative-count checks, not actual closure."""
import ast,copy,hashlib,importlib.util,json,os,resource,signal,sys,time
from pathlib import Path
H=Path(__file__).resolve().parent;P='sft31-current-attention-centered-BF16-training-resume-20261010-'
READER=H/(P+'runtime-reader-original6-v1.py');INVERSE=H/(P+'runtime-reader-original6-inverse-v1.json')
READ_LIMIT=16*2**20;logical=0;pins={};checks=[]
def read(path):
 global logical
 path=Path(path);raw=path.read_bytes();logical+=len(raw);assert logical<=READ_LIMIT
 pins[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());return raw

def passed(name):checks.append(name)
def reject(fn,name):
 try:fn()
 except ValueError:passed(name);return
 raise AssertionError('Did not reject '+name)

def run():
 require_cpu=os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 assert require_cpu;resource.setrlimit(resource.RLIMIT_AS,(4*2**30,)*2);signal.alarm(90);began=time.monotonic()
 reader_source=read(READER).decode();inv=json.loads(read(INVERSE));prior=read(inv['prior']['path']).decode()
 inverse=reader_source
 for old,new in reversed(inv['seams']):assert inverse.count(new)==1;inverse=inverse.replace(new,old)
 assert inverse==prior and inv['whole_inverse_exact'];passed('34 unique seams invert whole reader byte-exact to earned V2')
 spec=importlib.util.spec_from_file_location('held_original6_metadata_reader',READER);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 assert module.JOB_LABEL=='sft31_current_centered_BF16_attention_original6_resume_20261010_v1'
 assert module.COST['source_archive_bytes']==128*2**20 and module.COST['metadata_source_bytes']==32*2**20
 assert module.COST['tensor_payload_bytes']==module.COST['raw_trace_bytes']==0
 assert all(v is False for v in module.QUALIFICATION.values());passed('New namespace exact, source/metadata distinct bounded phases, qualification held')
 functions=[module.close,module.manual_receipt,module.validate_trajectory]
 for fn in functions:
  assert fn.__globals__ is module.__dict__
 assert module.validate_layer_stats.__globals__['require'] is module.helper.require
 assert module.validate_MLP_receipt.__globals__['MLP_MODULE_SHA']==module.helper.MLP_MODULE_SHA
 passed('Actual compiled callback/private validator global identities and canonical constants bound')
 prep=json.loads(read(module.PREP));proof=json.loads(read(prep['source_check']['proof']['path']))
 assert proof['passed'] and proof['executed_training_source_sha256']==prep['source_check']['executed_training_source_sha256']=='d773a7ab1e7c8071e510cda044f2a7e8a3f1afc356978c0efc80365510dcc141'
 assert prep['expected_original6_counts']['global_input_tokens']==sum(module.INPUT_TOKENS)==58910
 assert prep['expected_original6_counts']['global_target_tokens']==sum(module.TARGET_TOKENS)==2365
 passed('Actual original6 PREP/proof rendered-body and useful numerator joins')
 job=module.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/module.JOB_LABEL;active=job/'worker/candidate'
 result=json.loads(read(active/'result.json'));child=json.loads(read(active/'receipt.json'))
 assert result['measurement_scope']['batch_sha256']==module.BATCH_SHA256
 assert result['measured_loop']['useful_model_training_flops_estimate_total']==7229557560377344
 passed('Six known original global batch identities and original useful work match current actual metadata')
 for rank in range(6):
  raw,mlp,attention,runtime=(json.loads(read(active/name)) for name in
    (f'raw-resident-route-rank{rank}.json',f'inner-MLP-checkpoint-bypass-rank{rank}.json',f'centered-attention-original6-backward-rank{rank}.json',f'packed-retention-rank{rank}.json'))
  module.validate_layer_stats(raw);module.validate_MLP_receipt(mlp,rank);module.manual_receipt(attention,runtime,rank)
  rows=result['per_rank'][rank]['rows'];summary=module.validate_trajectory(rows,child)
  assert len(summary['inter_update_gap_seconds'])==5
  passed('Actual rank%d complete N6 raw/MLP/manual counts and ordered warm/reset/Adam1..6 UTC trajectory'%rank)
  if rank==0:
   bad=copy.deepcopy(raw);bad['stats']['layer_protocol']['private_VJP_calls']=1400
   reject(lambda:module.validate_layer_stats(bad),'Old update1 private-VJP count rejected')
   bad=copy.deepcopy(mlp);bad['stats']['expected_outer_layer_entries']=240
   reject(lambda:module.validate_MLP_receipt(bad,0),'Old update1 MLP count rejected')
   bad=copy.deepcopy(attention);bad['manual_attention_scopes'][0]['regions_restored']=360
   reject(lambda:module.manual_receipt(bad,runtime,0),'Old update1 attention restoration count rejected')
   for field,value in [('batch_index',0),('optimizer_step',1),('batch_sha256',module.BATCH_SHA256[0]),('nonzero_lora_a_gradient_count',0)]:
    bad=copy.deepcopy(rows);bad[6][field]=value
    reject(lambda:module.validate_trajectory(bad,child),'Wrong final '+field+' rejected')
   bad=copy.deepcopy(rows);bad[2]['started_utc']=bad[1]['started_utc']
   reject(lambda:module.validate_trajectory(bad,child),'Overlapping same-rank update clock rejected')
 assert 'SourcePass()' in ast.get_source_segment(reader_source,next(n for n in ast.parse(reader_source).body if isinstance(n,ast.FunctionDef) and n.name=='source_close'))
 passed('Fresh actual source/archive pass remains required by actual close, not executed in proof')
 assert not any(name in sys.modules for name in ('torch','triton','numpy','safetensors','transformers'))
 out=dict(schema='centered_original6_runtime_reader_source_scalar_proof_v1',passed=True,checks=len(checks),check_names=checks,
  source_only=True,actual_full_closure_executed=False,source_archive_pass_executed=False,tensor_reference_trace_payload_bytes=0,
  framework_imports=0,GPU_calls=0,reader=pins[str(READER)],inverse=pins[str(INVERSE)],metadata_source_logical_bytes=logical,
  logical_scope='Named explicit proof reads only; Python import source traffic is not included; no physical disk claim.',
  actual_small_metadata_pins=pins,wall_seconds=time.monotonic()-began,qualification=module.QUALIFICATION)
 path=H/(P+'runtime-proof-original6-v1.json')
 with path.open('x') as stream:json.dump(out,stream,sort_keys=True,indent=2);stream.write('\n')
 print(json.dumps({'passed':True,'checks':len(checks),'logical_bytes':logical,'wall_seconds':out['wall_seconds'],'output':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}));signal.alarm(0)
if __name__=='__main__':run()
