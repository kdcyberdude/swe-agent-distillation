"""Check the new observer in the actual image before any model/GPU startup."""
import json
from pathlib import Path
import subprocess

from prepare_partition import HERE,sha,save


def check():
    spec=json.loads((HERE/'policy_prefix_cold0_spec_v1.json').read_text())
    image_id=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image']],text=True).strip();assert image_id==spec['image_id']
    code=r'''import json,torch
from types import SimpleNamespace as S
from inference_31b_policy_witness import PolicyWitness
class PPMissingLayer:pass
class Gemma4Model:
    start_layer=0;end_layer=12
    layers=[object() for _ in range(12)]+[PPMissingLayer() for _ in range(48)]
    config=S(layer_types=['full_attention' if (i+1)%6==0 else 'sliding_attention' for i in range(60)])
    def modules(self):return [self]
model=Gemma4Model()
worker=S(rank=0,model_runner=S(get_model=lambda:model),vllm_config=S(parallel_config=S(tensor_parallel_size=1,pipeline_parallel_size=6,data_parallel_size=1),model_config=S(dtype=torch.bfloat16)))
before=PolicyWitness.gemma31b_partition_witness(worker)
fn=torch.compile(lambda x:x+1,backend='eager',fullgraph=True)
assert torch.equal(fn(torch.tensor([1.])),torch.tensor([2.]))
after=PolicyWitness.gemma31b_partition_witness(worker)
assert before['compiler_policy']['deterministic'] is True and after['compiler_policy']['deterministic'] is False
for row in (before,after):
    p=row['compiler_policy']
    assert p['batch_invariant'] and p['effective_deterministic'] and not p['vllm_batch_invariant'] and not p['global_deterministic']
    assert p['model_dtype']=='torch.bfloat16' and row['actual_layer_indices']==list(range(12)) and row['full_attention_indices']==[5,11]
    assert row['partition_env']=='12,12,8,9,7,12'
print(json.dumps(dict(passed=True,torch_version=torch.__version__,before=before,after=after,scope='Actual installed Torch/vLLM and new observer; synthetic loaded-module metadata, CPU eager graph only, no model invocation',model_startups=0,GPU_devices=0)))
'''
    command=['docker','run','--rm','--read-only','--tmpfs','/tmp:rw,size=128m','--network','none','--cpus','1','--memory','2g',
        '--mount','type=bind,src='+str(Path(spec['policy_witness_module']).parent)+',dst=/observer,readonly',
        '-e','PYTHONPATH=/observer','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1',
        '-e','TORCHINDUCTOR_DETERMINISTIC=1','-e','TORCHINDUCTOR_BATCH_INVARIANT=1','-e','VLLM_BATCH_INVARIANT=0','-e','VLLM_PP_LAYER_PARTITION=12,12,8,9,7,12',
        '--entrypoint','/usr/bin/python3',spec['image'],'-c',code]
    result=subprocess.run(command,capture_output=True,text=True,timeout=45)
    receipt=dict(command=command,image_id=image_id,returncode=result.returncode,stdout=result.stdout,stderr=result.stderr,observer_sha256=sha(Path(spec['policy_witness_module'])),source_sha256=sha(Path(__file__).resolve()))
    save(HERE/'policy_witness_installed_CPU_v1.json',receipt);assert result.returncode==0,result.stderr;print(result.stdout)


if __name__=='__main__':check()
