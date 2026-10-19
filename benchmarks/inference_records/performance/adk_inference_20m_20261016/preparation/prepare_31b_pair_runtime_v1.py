import hashlib,json,pathlib,shutil,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
spec=json.loads((perf/'research/inference_adk_31b_layout_screen_20261016_v3.json').read_text());old=pathlib.Path(spec['prepared']);new=art/'31b32k_native_pair_screen_v1';new.mkdir(exist_ok=True)
for name,digest in spec['prepared_sources_sha256'].items():
 source=old/name;assert sha(source)==digest;target=new/name;target.parent.mkdir(parents=True,exist_ok=True)
 if target.exists():
  if name!='runtime.py':assert sha(target)==digest
 else:shutil.copyfile(source,target)
source=(old/'runtime.py').read_text();before="    if torch.cuda.device_count() != 6:\n        raise ValueError('Expected exactly the six selected GPUs')"
after="""    gpu_count = 2 if c.get('reserved_two_gpu_screen') is True else 6
    if gpu_count == 2 and (
            (c['model'], c['tensor_parallel'], c['pipeline_parallel'], c['data_parallel']) !=
            ('gemma-4-31b-it-qat-w4a16-ct', 2, 1, 1) or
            os.environ.get('CUDA_VISIBLE_DEVICES') !=
            'GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67,GPU-1738707b-dfa6-96df-839a-a291d4272011'):
        raise ValueError('Two-device screen requires the reserved original 5090 pair and TP2/PP1')
    if torch.cuda.device_count() != gpu_count:
        raise ValueError('Unexpected selected GPU count')"""
assert source.count(before)==1 and source.count('range(6)')==1;patched=source.replace(before,after).replace('range(6)','range(gpu_count)')
target=new/'runtime.py'
if sha(target)!=spec['prepared_sources_sha256']['runtime.py']:assert target.read_text()==patched
else:target.write_text(patched)
spec['prepared']=str(new);spec['prepared_sources_sha256']['runtime.py']=sha(target)
(art/'preparation/31b_pair_runtime_prepared_v1.json').write_text(json.dumps(spec,indent=2)+'\n')
program='''import hashlib,importlib.util,json,os,pathlib,tempfile
from types import SimpleNamespace as NS
import torch
module=importlib.util.spec_from_file_location('pair_runtime','/reproduction/runtime.py');m=importlib.util.module_from_spec(module);module.loader.exec_module(m)
lock=json.loads(pathlib.Path('/reproduction/source-lock.json').read_text());m.importlib.metadata.version=lambda name:lock['package_versions'][name]
class StartReached(Exception):pass
class Server:
 log_path='/CPU_STUB_NATIVE_LOG'
 def build_cmd(self):return ['CPU_ONLY_NO_START']
 def start(self):raise StartReached()
 def stop(self):pass
m.prepare_submission=lambda c:None;m.server_objects=lambda c:(Server(),NS(adapters={}))
torch.cuda.get_device_name=lambda i:'CPU_STUB_'+str(i)
pair='GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67,GPU-1738707b-dfa6-96df-839a-a291d4272011'
base=dict(model='gemma-4-31b-it-qat-w4a16-ct',tensor_parallel=2,pipeline_parallel=1,data_parallel=1,reserved_two_gpu_screen=True)
cases=[]
for name,c,count,visible,allowed in [
 ('explicit_pair',base,2,pair,True),('default_six',{**base,'reserved_two_gpu_screen':False,'pipeline_parallel':3},6,'0,1,2,3,4,5',True),
 ('default_two_rejected',{**base,'reserved_two_gpu_screen':False},2,pair,False),('wrong_pair_rejected',base,2,'0,1',False),
 ('wrong_tp_rejected',{**base,'tensor_parallel':1},2,pair,False),('wrong_model_rejected',{**base,'model':'other'},2,pair,False),
 ('wrong_count_rejected',base,6,pair,False)]:
 m.WORK=pathlib.Path(tempfile.mkdtemp());torch.cuda.device_count=lambda:count;os.environ['CUDA_VISIBLE_DEVICES']=visible
 try:m.serve(c)
 except StartReached:
  assert allowed;report=json.loads((m.WORK/'server_config.json').read_text());assert len(report['gpu_names'])==count
  cases.append(dict(name=name,expected_accept=True,reached_server_start=True,names=count))
 except ValueError as error:
  assert not allowed,(name,str(error));cases.append(dict(name=name,expected_accept=False,rejected=True))
 else:raise AssertionError('Unexpected serving return')
proof=dict(passed=True,model_startups=0,cases=cases,runtime_sha256=hashlib.sha256(pathlib.Path('/reproduction/runtime.py').read_bytes()).hexdigest(),
 scope='Actual runtime.serve inside same serving image reaches server.start only for reserved exact-UUID TP2/PP1 and default six. Real wheelhouse file set/checksums checked; package version query explicitly stubbed to pinned organizer lock because this CPU test uses native interpreter. CUDA inventory/names, prepare_submission and server object/start are explicit stubs; no GPU/fit/performance/quality claim.')
pathlib.Path('/proof/31b_pair_actual_serve_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\\n');print(json.dumps(proof))
'''
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/reproduction','--mount',f'type=bind,source={new},target=/reproduction,readonly','--mount',f'type=bind,source={d},target=/proof','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
