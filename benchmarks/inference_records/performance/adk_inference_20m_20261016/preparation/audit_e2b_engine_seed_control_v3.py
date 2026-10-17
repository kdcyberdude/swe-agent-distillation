import hashlib,json,pathlib,sys
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_adk_e2b_batch_control import choices
from inference_adk_e2b_functional import contract
from inference_adk_metrics import parse_metrics
from inference_adk_request_screen import matched
from inference_quality import numeric_answer
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-api-engine-seed-control-native030-20261016-v3';specpath=root/'benchmarks/training_perf/research/inference_adk_e2b_batch_control_20261016_v3.json';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();spec=load(specpath);receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out']
for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
data,inputs,reference,scores=contract(spec);prompts={r['index']:r['prompt_token_ids'] for r in inputs if r['dataset']=='gsm8k'};run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);folder=run/'batch_control';declared=load(folder/'result.json');requests=[json.loads(s) for s in (folder/'requests.jsonl').read_text().splitlines()];responses=[json.loads(s) for s in (folder/'responses.jsonl').read_text().splitlines()]
assert len(requests)==len(responses)==14;phases={name:[] for name in ('serial_before','batch_first','serial_after','batch_repeat')}
for request,response in zip(requests,responses,strict=True):
 assert (request['phase'],request['indices'],request['rank'])==(response['phase'],response['indices'],response['rank']) and request['rank']==3
 rows=[prompts[i] for i in request['indices']];payload=request['payload'];assert payload['prompt']==(rows if len(rows)==6 else rows[0])
 assert payload['temperature']==0 and payload['seed']==42 and payload['max_tokens']==512 and not payload['add_special_tokens']
 for index,choice in zip(request['indices'],choices(response['reply'],rows),strict=True):
  answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data['gsm8k'][index]['answer'])
  row=dict(index=index,passed=passed,native_passed=scores['gsm8k',index],exact_to_original=choice['token_ids']==reference['gsm8k',index]['token_ids'],choice=choice)
  phases[request['phase']].append(row)
for rows in phases.values():assert [r['index'] for r in rows]==[396,402,408,414,420,426]
def pairs(a,b):return [dict(reply=dict(choices=[r['choice']])) for r in phases[a]],[dict(reply=dict(choices=[r['choice']])) for r in phases[b]]
for field,a,b in [('serial_repeats_match','serial_before','serial_after'),('batch_repeats_match','batch_first','batch_repeat'),('serial_vs_batch_match','serial_before','batch_first')]:assert declared[field]==matched(*pairs(a,b),cache=False)
for label in ('before','after'):
 row=load(folder/(label+'.metrics.json'));assert parse_metrics(row['raw'])==row['metrics'];assert any(k.startswith('vllm:num_preemptions_total{') for k in row['metrics']);assert sum(v for k,v in row['metrics'].items() if k.startswith('vllm:num_preemptions_total{'))==0
case408={name:dict(tokens=len(rows[2]['choice']['token_ids']),finish_reason=rows[2]['choice']['finish_reason'],passed=rows[2]['passed'],native_passed=rows[2]['native_passed']) for name,rows in phases.items()}
losses=[dict(phase=name,index=r['index']) for name,rows in phases.items() for r in rows if r['native_passed'] and not r['passed']]
original_exact=sum(r['exact_to_original'] for rows in phases.values() for r in rows)
repeat_counts={name:sum(a['choice']['token_ids']==b['choice']['token_ids'] for a,b in zip(phases[name],phases['serial_before' if name=='serial_after' else 'batch_first'],strict=True)) for name in ('serial_after','batch_repeat')}
c=load(run/'server_config.json');assert c['gpu_memory_utilization']==.8 and (c['tensor_parallel'],c['pipeline_parallel'],c['data_parallel'],c['context_length'])==(1,1,6,32768)
flags=c['vllm_extra_args'];assert flags[flags.index('--seed')+1]=='42' and '--enforce-eager' not in flags
import subprocess,re
relative=pathlib.Path(c['native_server_log_path']).relative_to('/kaggle/working')
raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)])
log=d/'e2b_engine_seed_v3_native.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
core=[line for line in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in line];assert core and all('seed=42,' in line for line in core)
sources=[log,job/'receipt.json',specpath,folder/'result.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'grades.jsonl',folder/'before.metrics.json',folder/'after.metrics.json',run/'server_config.json']
audit=dict(completed=True,promoted=False,full_quality_qualified=False,reject_before_full_corpus=bool(losses),canary_no_native_correct_losses=not losses,original_exact_responses=original_exact,native_correct_candidate_incorrect=losses,actual_engine_seed_in_native_logs=42,queue_wall_seconds=receipt['wall_seconds'],http_calls=14,model_responses=24,original_batch_indices=[396,402,408,414,420,426],
 serial_repeats_match=declared['serial_repeats_match'],batch_repeats_match=declared['batch_repeats_match'],serial_vs_batch_match=declared['serial_vs_batch_match'],exact_token_sequences_within_mode=repeat_counts,
 case408_by_phase=case408,original_stock_case408=dict(tokens=len(reference['gsm8k',408]['token_ids']),finish_reason=reference['gsm8k',408]['finish_reason'],passed=scores['gsm8k',408]),zero_preemptions=True,all_original_payloads_verified=True,
 limitations='Explicitengine seed42only CLIchange fromcompiledv1; requestseed42unchanged. Naturalstop same24responses/sixoriginalcompanions, originalfull1501reference preserved. Freshseed0and42engines also differinrestart, so resultdoesnotestablishseedasrootcause. Actualnativecorelogverifiesseed42. No fullcorpus/serving/Mirage orspeedpromotion; no per-workerUUIDRPC. Evenifcanarypasses, originalfullfunctionalcoverageandknownfailuresremainbinding.',
 source_sha256={str(p):sha(p) for p in sources})
(d/'e2b_engine_seed_closed_audit_v3.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},indent=2))
