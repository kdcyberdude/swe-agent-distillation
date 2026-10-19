import pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
program='''import hashlib,json,pathlib,tempfile
from types import SimpleNamespace as NS
import inference_qwen_gdn_warp_guard_worker as m
value=m.tuner();original=list(value.configs);assert len(original)==12 and {c.num_warps for c in original}=={2,4}
value.cache['CPU_ONLY_PREVIOUS']=original[-1];before=dict(value.cache);record=m.restrict(value,89)
assert not record['applied'] and value.configs==original and value.cache==before
record=m.restrict(value,120);assert record['applied'] and len(value.configs)==6 and {c.num_warps for c in value.configs}=={2} and not value.cache
try:m.restrict(value,120)
except ValueError:pass
else:raise AssertionError('Unexpected config space accepted')
value.configs=original;value.cache.clear();calls=[]
def load(self,*,load_dummy_weights=False):calls.append(load_dummy_weights)
def report(self,directory):
 folder=pathlib.Path(directory)/'gpu-CPU_ONLY';folder.mkdir();(folder/'report.json').write_text('{}');return dict(uuid='CPU_ONLY',rank=3)
m.NativeSnapshotWorker.load_model=load;m.NativeSnapshotWorker.native_snapshot_report=report
m.torch.cuda.get_device_properties=lambda device:NS(major=12,minor=0)
worker=object.__new__(m.NativeGDNWarpGuardWorker);worker.device='CPU_STUB_DEVICE';worker.load_model(load_dummy_weights=False)
assert calls==[False] and worker.gdn_guard['applied'] and len(value.configs)==6
value.cache['CPU_ONLY_NOT_HARDWARE']=value.configs[0];directory=pathlib.Path(tempfile.mkdtemp());worker.native_snapshot_report(directory)
saved=json.loads((directory/'gpu-CPU_ONLY/report.json').read_text())['native_GDN_warp_guard'];assert saved['selected'][0]['config']['num_warps']==2 and saved['source_sha256']==m.SOURCE_SHA256
proof=dict(passed=True,model_startups=0,worker_sha256=hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest(),source_sha256=m.SOURCE_SHA256,
 exact_image_native_tuner=True,SM89_configs_and_cache_preserved=True,SM120_only_existing_two_warp_configs=True,SM120_cache_invalidated_before_load=True,
 unexpected_config_space_rejected=True,actual_worker_load_report_flow=True,
 scope='CPU exact serving image, actual native Triton autotuner/source identity and worker methods. CUDAproperties/base model loading/report/selected-config cache entries are explicit CPU stubs; no real GPU execution, accuracy, repeatability, quality or speed claim. Candidate remains unadmitted pending common-input diagnosis.')
pathlib.Path('/proof/qwen_gdn_warp_guard_worker_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\\n');print(json.dumps(proof))
'''
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/source','--mount',f'type=bind,source={perf},target=/source,readonly','--mount',f'type=bind,source={d},target=/proof','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
