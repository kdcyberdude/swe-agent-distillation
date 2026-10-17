import hashlib,json,pathlib,sys,traceback
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016';prep=d/'preparation';q=root/'benchmarks/results/training_perf/gpu_queue/jobs';sys.path.insert(0,str(prep))
from retain_inference_evidence import retain
read=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();rows=lambda p:list(map(json.loads,p.read_text().splitlines()))
job=q/'adk-e2b-32k-native-state-control-native030-20261017-v2';generation=job/'worker/generation';sources=[]
try:
 receipt=read(job/'receipt.json');manifest=read(job/'job.json');specpath=pathlib.Path(manifest['command'][manifest['command'].index('--spec')+1]);spec=read(specpath);prior=read(pathlib.Path(spec['closed_control_audit']))
 for name,digest in manifest['source_sha256'].items():assert sha(pathlib.Path(name))==digest and sha(job/'sources'/digest)==digest
 assert sha(pathlib.Path(spec['closed_control_audit']))==spec['closed_control_audit_sha256'] and prior['completed']
 expected_path=next(pathlib.Path(p) for p in prior['source_sha256'] if p.endswith('/generation/outputs.jsonl'));assert sha(expected_path)==prior['source_sha256'][str(expected_path)]
 expected=rows(expected_path)[:9];actual=rows(generation/'outputs.jsonl') if (generation/'outputs.jsonl').exists() else [];requests=rows(generation/'requests.jsonl') if (generation/'requests.jsonl').exists() else [];inputs=read(pathlib.Path(spec['input']));mismatches=[]
 for i,row in enumerate(actual):
  reference=expected[i];assert (row['call'],row['phase'],row['dataset'],row['index'],row['actual_prompt_token_ids'])==tuple(reference[k] for k in ['call','phase','dataset','index','actual_prompt_token_ids'])
  assert row['metrics'] and not row['metrics']['is_corrupted'] and row['metrics']['num_preemptions']==0
  if any(row[k]!=reference[k] for k in ['token_ids','text','finish_reason']):mismatches.append(dict(response=i,index=row['index'],phase=row['phase'],tokens=len(row['token_ids']),reference_tokens=len(reference['token_ids'])))
 assert len(actual)<=9
 for call,group in zip(requests,[inputs['requests']]+[[r] for r in inputs['requests'][:3]],strict=False):
  assert call['prompts']==[dict(prompt_token_ids=r['prompt_token_ids']) for r in group] and call['indices']==[r['index'] for r in group] and call['sampling']==dict(temperature=0.,max_tokens=512,seed=None,logprobs=None)
 reproduced=len(actual)==9 and len(requests)==4 and not mismatches
 statepath=generation/'state/state.json';state=read(statepath) if statepath.exists() else None;capture=None
 if state is not None:
  identity=state['identity'];assert identity['uuid']==inputs['gpu_uuid'] and identity['dtype']=='torch.bfloat16' and identity['quantization'] is None and (identity['context_length'],identity['seed'],identity['enforce_eager'])==(32768,42,False) and (identity['tensor_parallel'],identity['pipeline_parallel'])==(1,1) and not identity['prefix_caching'] and not identity['fast_prefill']
  tensor_keys=[(r['kind'],r['name']) for r in state['tensors']];assert state['tensors'] and len(set(tensor_keys))==len(tensor_keys) and state['before_ns']<state['after_ns']
  for tensor in state['tensors']:assert tensor['device_type'] in ('cuda','cpu') and tensor['bytes']>0 and len(tensor['sha256'])==64 and all(c in '0123456789abcdef' for c in tensor['sha256'])
  assert len(state['native_source_sha256'])==13 and all(state['native_source_sha256'].values())
  capture=dict(registered_tensors=len(state['tensors']),registered_tensor_bytes=sum(r['bytes'] for r in state['tensors']),snapshot_wall_seconds=(state['after_ns']-state['before_ns'])/1e9,logical_input=state['logical_input'],persistent_GPU_input_first_token=state['persistent_GPU_input_first_token'],state_sha256=sha(statepath),scope='Registered parameters/buffers and selectedsettings only; dynamic plainTensorattributes are not included. CPU logical matching retiredslots do not establish full consumedGPUinputhistory. No weights exported.')
 sources=[job/'receipt.json',job/'job.json',specpath,pathlib.Path(spec['closed_control_audit']),expected_path,pathlib.Path(__file__)]+[p for p in [generation/'outputs.jsonl',generation/'requests.jsonl',generation/'completion.json',statepath] if p.exists()]
 passed=receipt['exit_code']==0 and not receipt['timed_out'] and reproduced and state is not None
 result=dict(completed=passed,promoted=False,exact_original_nine_response_control_reproduced=reproduced,model_responses=len(actual),response_mismatches=mismatches,loaded_state_capture=capture,full_quality_qualified=False,final600second_comparison=False,API_state_comparison_complete=False,queue_wall_seconds=receipt['wall_seconds'],source_sha256={str(p):sha(p) for p in sources},scope='Independent actualconsumedprompt/sampling/callorder/outputtoken-text-finish/preemption and registeredstatecapture verification for originalMP0 control. Onlyexactreproduction permits later diagnosticcomparison. Previousfullreference/API85/408failures remain binding. No causalrootcause, fullquality, speed or Miragecredit; no automaticGPU successor.')
 (prep/'e2b_native_state_control_closed_audit_v2.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k not in ['source_sha256','loaded_state_capture']},indent=2))
 if not passed:raise ValueError('Native observation control did not reproduce or capture')
except BaseException:
 failure=prep/'e2b_native_state_control_audit_attempt_failure_v2.json';failure.write_text(json.dumps(dict(passed=False,traceback=traceback.format_exc()),indent=2)+'\n');raise
finally:retain(job,d/'e2b_native_state_control_v2/queue')
