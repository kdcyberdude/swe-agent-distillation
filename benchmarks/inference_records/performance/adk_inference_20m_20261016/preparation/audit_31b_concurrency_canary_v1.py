import hashlib,json,math,pathlib,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(perf));sys.path.insert(0,'/tmp')
from inference_adk_31b_concurrency_canary import contract
from inference_adk_31b_functional import CAPS,CANARIES
from inference_adk_metrics import parse_metrics
from inference_quality import code_answer,datasets,numeric_answer,sandbox
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();job=q/'adk-31b-32k-concurrency2-canary-native030-20261017-v1';receipt=read(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];manifest=read(job/'job.json');specpath=pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]);spec=read(specpath);contract(spec)
for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
run=pathlib.Path(read(job/'worker/campaign_location.json')['directory']);folder=run/'concurrency_canary';result=read(folder/'result.json');calls=list(map(json.loads,(folder/'requests.jsonl').read_text().splitlines()));replies=list(map(json.loads,(folder/'responses.jsonl').read_text().splitlines()));stored=list(map(json.loads,(folder/'grades.jsonl').read_text().splitlines()));assert len(calls)==len(replies)==len(stored)==result['completed_responses']
expected=[(repeat,kind,index) for repeat in range(2) for kind,indices in CANARIES for index in indices];assert [(r['repeat'],r['dataset'],r['index']) for r in calls]==expected[:len(calls)] and len(calls)%2==0
data=datasets(spec);inputs={(r['dataset'],r['index']):r for r in map(json.loads,pathlib.Path(spec['requests']).read_text().splitlines())};stock={(r['dataset'],r['index']):r for r in map(json.loads,pathlib.Path(spec['b1_reference']['outputs']).read_text().splitlines())};scores={(r['dataset'],r['index']):r['passed'] for r in map(json.loads,pathlib.Path(spec['b1_reference']['grades']).read_text().splitlines())};losses=[];unstable=[];previous={};grades=[];intervals=[]
for n,call in enumerate(calls,1):
 assert call['call']==n;kind,index=call['dataset'],call['index'];key=kind,index;row=next(r for r in replies if r['call']==n);payload=call['payload'];choice=row['reply']['choices'][0]
 assert payload==dict(model=spec['overrides']['model'],prompt=inputs[key]['prompt_token_ids'],add_special_tokens=False,temperature=0.,seed=42,max_tokens=CAPS[kind],return_token_ids=True)
 usage=row['reply']['usage'];assert usage['prompt_tokens']==len(payload['prompt']) and usage['completion_tokens']==len(choice['token_ids']) and usage['prompt_tokens_details']['cached_tokens']==0 and 0<len(choice['token_ids'])<=CAPS[kind] and choice['finish_reason'] in ('stop','length');assert row['after_ns']>row['before_ns'];intervals.append((row['before_ns'],row['after_ns']))
 exact=choice['token_ids']==stock[key]['token_ids'] and choice['text']==stock[key]['text']
 if exact:passed=scores[key]
 elif kind=='humaneval':passed=sandbox(code_answer(choice['text'],data[kind][index]),data[kind][index],spec['docker_image'])
 else:
  answer=numeric_answer(choice['text']);passed=answer is not None and answer==numeric_answer(data[kind][index]['answer'])
 saved=stored[n-1];assert (saved['repeat'],saved['dataset'],saved['index'])==(call['repeat'],kind,index) and saved['native_B1_passed']==scores[key] and saved['candidate_passed']==passed and saved['native_B1_tokens_and_text_identical']==exact
 grades.append(dict(repeat=call['repeat'],dataset=kind,index=index,native_B1_passed=scores[key],candidate_passed=bool(passed),exact_native_B1=exact))
 if scores[key] and not passed:losses.append(dict(dataset=kind,index=index))
 if call['repeat'] and any(choice[k]!=previous[key][k] for k in ('token_ids','text','finish_reason')):unstable.append(dict(dataset=kind,index=index))
 previous[key]=choice
peak=count=0
for stamp,change in sorted([(a,1) for a,b in intervals]+[(b,-1) for a,b in intervals]):count+=change;peak=max(peak,count)
assert peak==2
for n in range(0,len(intervals)-2,2):assert max(b for a,b in intervals[n:n+2])<=min(a for a,b in intervals[n+2:n+4])
assert result['native_correct_candidate_incorrect']==losses and result['repeat_mismatches']==unstable and result['short_gate_passed']==(len(calls)==24 and not losses and not unstable)
for label in ['before','after']:
 value=read(folder/(label+'.metrics.json'));parsed=parse_metrics(value['raw']);assert parsed.keys()==value['metrics'].keys() and all(v==value['metrics'][k] or math.isnan(v) and math.isnan(value['metrics'][k]) for k,v in parsed.items());keys=[k for k in parsed if k.startswith('vllm:num_preemptions_total{')];assert keys and all(parsed[k]==0 for k in keys)
workers=read(folder/'actual_workers.json');assert len(workers)==6 and {r['rank'] for r in workers}==set(range(6))
for row in workers:assert row['uuid']==spec['serving_gpu_uuids'][row['rank']] and row['name']=='VLLM::Worker_PP'+str(row['rank'])
config=read(run/'server_config.json');relative=pathlib.Path(config['native_server_log_path']).relative_to('/kaggle/working');raw=subprocess.check_output(['docker','run','--rm','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','1g','--entrypoint','/bin/cat','--mount',f'type=bind,source={run},target=/run,readonly',spec['image_id'],str(pathlib.Path('/run')/relative)]);log=prep/'31b_concurrency2_canary_native_server_v1.log'
if log.exists():assert log.read_bytes()==raw
else:log.write_bytes(raw)
lines=[l for l in raw.decode(errors='replace').splitlines() if 'Initializing a V1 LLM engine' in l];assert lines and all(all(v in l for v in ['seed=42,','tensor_parallel_size=1,','pipeline_parallel_size=6,','dtype=torch.bfloat16,','quantization=compressed-tensors,','enforce_eager=False,','max_seq_len=32768,','enable_prefix_caching=False,']) for l in lines)
sources=[job/'receipt.json',job/'job.json',specpath,folder/'result.json',folder/'requests.jsonl',folder/'responses.jsonl',folder/'grades.jsonl',folder/'before.metrics.json',folder/'after.metrics.json',folder/'actual_workers.json',log,run/'server_config.json',pathlib.Path(__file__),*[pathlib.Path(p) for p in spec['b1_reference']['sha256']]]
proof=dict(completed=True,promoted=False,short_canary_passed=result['short_gate_passed'],full_quality_qualified=False,final600second_comparison=False,independent_HTTP_request_peak=peak,completed_responses=len(calls),unrun_responses=24-len(calls),native_B1_correct_candidate_incorrect=losses,repeat_mismatches=unstable,independent_grades=grades,zero_preemptions=True,actual_canonical_PP6_UUIDs_verified=True,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='Native originalPP6/QAT/BF16/compileddefaults/seed42/.8/APCoff/32K; changeonlyHTTPconcurrency2. Payload/caps/publicgrading/qualified1458correctreference verified; exactoutputs reuseindependentB1grades, othercode usesoriginalpublicsandbox. ActualHTTPintervalpeak2 isnot proof everyGPUkernel usedM2. Firstlosspair/repeatinstabilitystopsremainingcalls. This24responsemaximum canary cannotqualify longhistories/full1501/final600s orMirage; no causal speedratio fromunmatchedfullqualitytimings.')
(prep/'31b_concurrency2_canary_closed_audit_v1.json').write_text(json.dumps(proof,indent=2)+'\n');retain(job,d/'31b_concurrency2_canary_v1/queue');retain(run,d/'31b_concurrency2_canary_v1/run');print(json.dumps({k:proof[k] for k in ['short_canary_passed','completed_responses','native_B1_correct_candidate_incorrect','repeat_mismatches','queue_wall_seconds']},indent=2))
