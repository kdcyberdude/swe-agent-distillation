import hashlib,json,pathlib,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf))
from inference_adk_e2b_functional import contract
from inference_e2b_offline_control import validate_inputs,UUID,INDICES
from inference_quality import numeric_answer
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-offline-companion-control-native030-20261016-v1';specpath=perf/'research/inference_e2b_offline_control_20261016_v1.json';spec=json.loads(specpath.read_text());referencepath=pathlib.Path(spec['reference_contract']);assert sha(referencepath)==spec['reference_contract_sha256'];original=json.loads(referencepath.read_text());data,requests,reference,scores=contract(original)
receipt=json.loads((job/'receipt.json').read_text());assert receipt['exit_code']==0 and not receipt['timed_out']
path=pathlib.Path(spec['input']);assert sha(path)==spec['input_sha256'];inputs=json.loads(path.read_text());validate_inputs(inputs);expected={r['index']:r['prompt_token_ids'] for r in inputs['requests']}
g=job/'worker/generation';completion=json.loads((g/'completion.json').read_text());provenance=json.loads((g/'provenance.json').read_text());assert completion['completed'] and completion['responses']==12 and not completion['full_quality_qualified']
assert provenance['input_sha256']==sha(path) and provenance['config']==inputs['config'] and provenance['multiprocessing']=='0'
assert provenance['sampling']==dict(temperature=0.,max_tokens=512,seed=None,logprobs=None)
assert len(provenance['actual_workers'])==1 and provenance['actual_workers'][0]['uuid'].removeprefix('GPU-')==UUID.removeprefix('GPU-')
rows=[json.loads(l) for l in (g/'outputs.jsonl').open()];assert len(rows)==12 and {(r['repeat'],r['index']) for r in rows}=={(r,i) for r in range(2) for i in INDICES};records={(r['repeat'],r['index']):r for r in rows};out=[]
for r in rows:
 i=r['index'];assert r['dataset']=='gsm8k' and r['actual_prompt_token_ids']==expected[i] and r['metrics'] is not None and not r['metrics']['is_corrupted'] and r['metrics']['num_preemptions']==0
 assert r['token_ids'] and len(r['token_ids'])<=512 and r['finish_reason'] in ('stop','length') and r['logprobs'] is None
 a=numeric_answer(r['text']);passed=a is not None and a==numeric_answer(data['gsm8k'][i]['answer']);ref=reference['gsm8k',i];first=next((j for j,(x,y) in enumerate(zip(r['token_ids'],ref['token_ids'])) if x!=y),min(len(r['token_ids']),len(ref['token_ids'])))
 out.append(dict(repeat=r['repeat'],index=i,passed=passed,native_passed=scores['gsm8k',i],tokens=len(r['token_ids']),finish_reason=r['finish_reason'],original_tokens_identical=r['token_ids']==ref['token_ids'],first_changed_token=first if r['token_ids']!=ref['token_ids'] else None))
old=json.loads((pathlib.Path(original['reference_generation'])/'stock-gpu0/provenance.json').read_text());model=pathlib.Path(inputs['config']['model']);assert sha(model/'config.json')==old['model_config_sha256']
assert [dict(name=p.name,bytes=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in sorted(model.glob('*.safetensors'))]==old['weights']
losses=[dict(repeat=r['repeat'],index=r['index']) for r in out if r['native_passed'] and not r['passed']]
paths=[specpath,referencepath,path,job/'receipt.json',g/'provenance.json',g/'completion.json',g/'outputs.jsonl',g/'repeat0.json',g/'repeat1.json']
audit=dict(completed=True,promoted=False,full_quality_qualified=False,diagnostic=True,original_batch_indices=INDICES,queue_wall_seconds=receipt['wall_seconds'],original_model_config_and_weight_metadata_match=True,actual_worker_UUID_verified=True,actual_prompt_ids_verified=True,zero_preemptions=True,same_engine_token_repeats_identical=all(records[0,i]['token_ids']==records[1,i]['token_ids'] for i in INDICES),original_token_sequences_identical=sum(r['original_tokens_identical'] for r in out),responses=out,native_correct_candidate_incorrect=losses,case408=[r for r in out if r['index']==408],scope='Native offline sameimage/originalMP0/B6/config/6prompts/naturalgreedy512seedNone/noLogprobs only. Original priorwarming batches not replayed. Full1501reference/hash retained; cannot establish fullcorpus quality, API equivalence, Mirage or speed gain. Loaded weight tensor bytes were not instrumented; original model config SHA and file metadata match.',source_sha256={str(p):sha(p) for p in paths})
p=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/e2b_offline_control_closed_audit_v1.json';p.write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},indent=2))
