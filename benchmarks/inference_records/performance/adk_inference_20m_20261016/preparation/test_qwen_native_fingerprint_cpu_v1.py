import pathlib,subprocess
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation'
program='''import hashlib,json,pathlib,tempfile
from types import SimpleNamespace as NS
import torch
import inference_qwen_native_fingerprint_worker as m
weight=torch.ones(128,128,dtype=torch.float8_e4m3fn);scale=torch.ones(1,1,dtype=torch.float32);last=[]
def native(a,w,sa,sb,block_size,output_dtype):
 output=torch.full(a.shape,3,dtype=output_dtype);last.append(output);return output
m.fp8_utils.w8a8_triton_block_scaled_mm=native
def load(self,*,load_dummy_weights=False):
 self.parallel_config=NS(rank=3);self.native_snapshot=dict(armed=False,captures=[])
 self.get_model=lambda:NS(named_modules=lambda:[('model.target',NS(weight=weight,weight_scale_inv=scale))])
def report(self,directory):
 folder=pathlib.Path(directory)/'gpu-CPU_ONLY';folder.mkdir();(folder/'report.json').write_text('{}');return dict(uuid='CPU_ONLY',rank=3)
m.NativeSnapshotWorker.load_model=load;m.NativeSnapshotWorker.native_snapshot_report=report
worker=object.__new__(m.NativeFingerprintWorker);worker.load_model();a=torch.ones(1632,128,dtype=torch.float8_e4m3fn);sa=torch.ones(1632,1,dtype=torch.float32)
assert worker.native_mm(a,weight,sa,scale,[128,128],torch.bfloat16) is last[-1] and not worker.fingerprints
worker.native_snapshot_arm()
for rows in (1632,1632,839):
 output=worker.native_mm(a[:rows],weight,sa[:rows],scale,[128,128],torch.bfloat16);assert output is last[-1]
 values=worker.fingerprints[-1]['tensors'];assert values['a']['sha256']==hashlib.sha256(a[:rows].view(torch.uint8).numpy().tobytes()).hexdigest()
 assert values['output']['sha256']==hashlib.sha256(output.view(torch.uint8).numpy().tobytes()).hexdigest()
with torch.device('meta'):assert m.fingerprint(a)['sha256']==worker.fingerprints[0]['tensors']['a']['sha256']
saved=json.dumps(worker.fingerprints);a.zero_();sa.zero_();last[-1].zero_();assert json.dumps(worker.fingerprints)==saved
directory=pathlib.Path(tempfile.mkdtemp());result=worker.native_snapshot_report(directory);assert result['native_FP8_full_fingerprints']==3
worker.fingerprint_armed=True
try:worker.native_mm(a[:1],weight,sa[:1],scale,[128,128],torch.bfloat16)
except ValueError:pass
else:raise AssertionError('Nonprefill accepted')
proof=dict(passed=True,model_startups=0,worker_sha256=hashlib.sha256(pathlib.Path(m.__file__).read_bytes()).hexdigest(),
 actual_worker_load_model_and_native_mm=True,original_return_object=True,unarmed_no_fingerprints=True,full_tensors_SHA_checked=True,
 required_three_real_chunk_counts=True,wrong_row_shape_rejected=True,report_roundtrip=True,
 scope='CPU in exact serving image with actual F8/F32/BF16 tensors and worker methods. Base loading/headreport/nativeFP8arithmetic are explicit stubs. Hash covers all represented rows; no GPU, numerics, performance or quality claim.')
pathlib.Path('/proof/qwen_native_fingerprint_worker_cpu_v1.json').write_text(json.dumps(proof,indent=2)+'\\n');print(json.dumps(proof))
'''
subprocess.run(['docker','run','--rm','-i','--network','none','--cpuset-cpus','30-31','--cpus','2','--memory','4g','--entrypoint','/usr/bin/python3','-e','CUDA_VISIBLE_DEVICES=','-e','NVIDIA_VISIBLE_DEVICES=void','-e','OMP_NUM_THREADS=1','-e','PYTHONPATH=/source','--mount',f'type=bind,source={perf},target=/source,readonly','--mount',f'type=bind,source={d},target=/proof','gemma-swe-adk-perf:0.30.0-split-v1','-'],input=program,text=True,check=True)
