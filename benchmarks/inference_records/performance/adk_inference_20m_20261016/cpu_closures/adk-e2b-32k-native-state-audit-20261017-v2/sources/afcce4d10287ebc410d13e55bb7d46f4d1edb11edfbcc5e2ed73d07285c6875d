import dataclasses,hashlib,json,os,pathlib,subprocess,sys,types
from unittest.mock import patch
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';sys.path.insert(0,str(perf));import inference_e2b_offline_control as m
from gpu_queue import UUIDS
from inference_quality import datasets,prompt
specpath=perf/'research/inference_e2b_offline_control_20261016_v1.json';spec=json.loads(specpath.read_text());inputs=json.loads(pathlib.Path(spec['input']).read_text());original=json.loads(pathlib.Path(spec['reference_contract']).read_text());data=datasets(original)
commands=[]
def record(command,**kwargs):commands.append(command);return types.SimpleNamespace(returncode=0)
art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016/preparation');output=art/'e2b_offline_controller_CPU_v1';args=types.SimpleNamespace(spec=specpath,output=output)
with patch.dict(os.environ,dict(CUDA_VISIBLE_DEVICES=','.join(UUIDS))),patch.object(m.subprocess,'run',record):m.run(args,spec)
launch=commands[0];assert len(commands)==2 and commands[1][:3]==['docker','rm','-f']
assert launch[launch.index('--gpus')+1]=='"device=0"' and 'CUDA_VISIBLE_DEVICES='+m.UUID in launch
assert '--enforce-eager' not in launch and launch[launch.index('--entrypoint')+1]=='/usr/bin/timeout' and '540s' in launch
assert launch[-6:]==['/reproduction/benchmarks/training_perf/inference_e2b_offline_control.py','worker','--input','/inputs.json','--output','/out/generation']
assert inputs['config']==json.loads((pathlib.Path(original['reference_generation'])/'stock-gpu0/provenance.json').read_text())['config']
pairs=[dict(question=prompt('gsm8k',data['gsm8k'][r['index']]),ids=r['prompt_token_ids']) for r in inputs['requests']]
program='''import json,pathlib,torch,sys
sys.path.insert(0,'/reproduction/benchmarks/training_perf')
from transformers import AutoTokenizer
from vllm import SamplingParams
from inference_bench import chat_prompt
import inference_e2b_offline_control as m
x=json.loads(pathlib.Path('/inputs.json').read_text());m.validate_inputs(x);assert not torch.cuda.is_initialized()
t=AutoTokenizer.from_pretrained(x['config']['model'],local_files_only=True)
for r in PAIRS:assert chat_prompt(t,r['question'])['prompt_token_ids']==r['ids']
p=SamplingParams(temperature=0,max_tokens=512)
assert p.seed is None and p.logprobs is None and not p.ignore_eos and p.max_tokens==512 and p.temperature==0
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,actual_image_worker_import=True,original_six_prompt_tokenization_identical=True,original_offline_sampling_constructor=True,CUDA_initialized=False)))
'''.replace('PAIRS',repr(pairs))
model=inputs['config']['model'];command=['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','--entrypoint','/usr/bin/python3']
for source,target in [(spec['input'],'/inputs.json'),(spec['frozen'],'/reproduction/benchmarks/training_perf'),(model,model)]:command+=['--mount',f'type=bind,source={source},target={target},readonly']
command += [spec['image_id'],'-'];result=subprocess.run(command,input=program,capture_output=True,text=True,check=True)
image=json.loads(next(line for line in reversed(result.stdout.splitlines()) if line.startswith('{')))
proof=dict(passed=True,actual_controller_completed_with_Docker_boundary_recorded=True,actual_original_full1501_reference_contract_verified=True,actual_image=image,model_startups=0,queue_gpus=UUIDS,actual_worker_gpu=m.UUID,Docker_gpu_option='device=0',timeout_seconds=540,spec_sha256=hashlib.sha256(specpath.read_bytes()).hexdigest(),worker_sha256=hashlib.sha256((perf/'inference_e2b_offline_control.py').read_bytes()).hexdigest(),scope='CPU preparation only. Actual fullcontroller/referencehashes/inputIDs/Dockerflow and frozenimage tokenizer/import/nativeSamplingParams pass; no GPU generation, quality or speed claim.')
p=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation/e2b_offline_control_CPU_v1.json';p.write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))
