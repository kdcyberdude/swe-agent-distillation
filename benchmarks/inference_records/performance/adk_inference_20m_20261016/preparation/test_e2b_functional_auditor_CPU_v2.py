import copy,hashlib,importlib.util,io,json,pathlib,sys
from unittest.mock import patch
path=pathlib.Path('/tmp/audit_e2b_api_functional_v2.py');module=importlib.util.spec_from_file_location('e2b_closed_auditor',path);auditor=importlib.util.module_from_spec(module);module.loader.exec_module(auditor)
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');q=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-e2b-32k-uncached-api-functional-native030-20261016-v1';run=pathlib.Path(json.loads((q/'worker/campaign_location.json').read_text())['directory']);folder=run/'functional';open_original=pathlib.Path.open;checked=[]
def negative(name,file,change):
 target=folder/file;rows=[json.loads(l) for l in target.open()];change(rows);text='\n'.join(map(json.dumps,rows))+'\n'
 def opened(p,mode='r',*args,**kwargs):
  if p==target and mode=='r':return io.StringIO(text)
  return open_original(p,mode,*args,**kwargs)
 with patch.object(pathlib.Path,'open',opened):
  try:auditor.audit(1)
  except (AssertionError,ValueError,KeyError):checked.append(name)
  else:raise AssertionError('Auditor accepted '+name)
negative('changed original prompt','requests.jsonl',lambda r:r[0]['payload']['prompt'].__setitem__(0,r[0]['payload']['prompt'][0]+1))
negative('changed physical rank','requests.jsonl',lambda r:r[0].__setitem__('rank',(r[0]['rank']+1)%6))
negative('changed cap','requests.jsonl',lambda r:r[0]['payload'].__setitem__('max_tokens',513))
negative('missing response','outputs.jsonl',lambda r:r.pop())
negative('cache reuse','outputs.jsonl',lambda r:r[0]['reply']['usage']['prompt_tokens_details'].__setitem__('cached_tokens',1))
negative('overlap on same replica','outputs.jsonl',lambda r:r[6].__setitem__('before_ns',0))
negative('wrong retained grade','outcomes.jsonl',lambda r:r[-1].__setitem__('candidate_passed',not r[-1]['candidate_passed']))
assert len(checked)==7
out=dict(passed=True,negative_cases=checked,GPU_startups=0,scope='Seven mutations of actual closed original API failure records rejected by independent auditor. All inputs/outputs/sourcebytes remain untouched; only text read is intercepted. No model generation, duplicate GPU checks or new quality evidence.',source_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest()});d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';(d/'e2b_functional_auditor_actual_record_CPU_v2.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
