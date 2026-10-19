"""Reproduce the actual native wrapper hierarchy using empty CPU modules."""
import json
from pathlib import Path
import subprocess

from prepare_partition import HERE,PERF,sha,save


def check():
    spec=json.loads((HERE/'singleton_fit_spec_v1.json').read_text())
    code=r'''import hashlib,inspect,json,torch
import vllm.platforms as platforms
from vllm.platforms.cpu import CpuPlatform
platforms._current_platform=CpuPlatform()
from vllm.model_executor.models.gemma4 import Gemma4Model,Gemma4ForCausalLM
from vllm.model_executor.models.gemma4_mm import Gemma4ForConditionalGeneration
from inference_31b_singleton_witness import loaded_model
def empty(cls):
    value=cls.__new__(cls);torch.nn.Module.__init__(value);return value
model=empty(Gemma4Model);model.embed_tokens=torch.nn.Embedding(1,1,dtype=torch.bfloat16)
language=empty(Gemma4ForCausalLM);language.model=model;language.lm_head=torch.nn.Linear(1,1,bias=False,dtype=torch.bfloat16);language.lm_head.weight=model.embed_tokens.weight
wrapper=empty(Gemma4ForConditionalGeneration);wrapper.language_model=language
assert not hasattr(wrapper,'lm_head') and loaded_model(wrapper)==(model,True)
language.lm_head.weight=torch.nn.Parameter(torch.zeros_like(model.embed_tokens.weight))
assert loaded_model(wrapper)==(model,False)
wrapper.other_language=empty(Gemma4ForCausalLM)
try:loaded_model(wrapper)
except ValueError:pass
else:raise AssertionError('Duplicate loaded language model accepted')
paths={inspect.getsourcefile(cls) for cls in (Gemma4Model,Gemma4ForCausalLM,Gemma4ForConditionalGeneration)}
print(json.dumps(dict(passed=True,CPU_cases=3,actual_native_classes=True,real_model_constructors_called=0,GPU_devices=0,checkpoint_tensors_loaded=0,fixture='Empty native torch.nn.Module instances with one synthetic CPU BF16 parameter; wrapped alias/untied/duplicate checks',native_source_sha256={p:hashlib.sha256(open(p,'rb').read()).hexdigest() for p in paths})))
'''
    command=['docker','run','--rm','--read-only','--tmpfs','/tmp:rw,size=128m','--network','none','--cpus','1','--memory','2g',
        '--mount','type=bind,src='+str(PERF)+',dst=/observer,readonly','-e','PYTHONPATH=/observer','-e','NVIDIA_VISIBLE_DEVICES=void','-e','CUDA_VISIBLE_DEVICES=','-e','OMP_NUM_THREADS=1',
        '--entrypoint','/usr/bin/python3',spec['image'],'-c',code]
    run=subprocess.run(command,capture_output=True,text=True,timeout=60);receipt=dict(command=command,returncode=run.returncode,stdout=run.stdout,stderr=run.stderr,observer_sha256=sha(PERF/'inference_31b_singleton_witness.py'),source_sha256=sha(Path(__file__).resolve()))
    save(HERE/'singleton_wrapper_installed_CPU_v1.json',receipt);assert run.returncode==0,run.stderr;print(run.stdout)


if __name__=='__main__':check()
