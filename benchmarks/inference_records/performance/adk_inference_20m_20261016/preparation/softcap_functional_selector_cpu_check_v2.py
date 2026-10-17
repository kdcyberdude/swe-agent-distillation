from types import SimpleNamespace,MethodType
import json
import torch
from vllm.config import CompilationMode,CUDAGraphMode
from vllm.model_executor.layers.logits_processor import LogitsProcessor
import inference_mirage_functional_worker as module
from inference_mirage_softcap_adk_worker import SoftcapMirageWorker
layer=object.__new__(LogitsProcessor);torch.nn.Module.__init__(layer)
candidate=MethodType(lambda self,*a,**kw:None,layer)
def load(self,**kw):
 self.mirage_uuid='cpu';self.mirage_states=[dict(key='logits_processor')]
 self.mirage_kernel=SimpleNamespace(hits=lambda device:7);layer.forward=candidate
worker=object.__new__(module.SoftcapFunctionalWorker)
worker.model_config=SimpleNamespace(enforce_eager=True)
worker.vllm_config=SimpleNamespace(compilation_config=SimpleNamespace(mode=CompilationMode.NONE,cudagraph_mode=CUDAGraphMode.NONE))
worker.parallel_config=SimpleNamespace(rank=0);worker.get_model=lambda:SimpleNamespace(named_modules=lambda:[('logits_processor',layer)])
original=SoftcapMirageWorker.load_model;sync=torch.cuda.synchronize;device=torch.cuda.current_device
SoftcapMirageWorker.load_model=load;torch.cuda.synchronize=lambda:None;torch.cuda.current_device=lambda:0
try:
 worker.load_model();assert layer.forward.__func__ is LogitsProcessor.forward
 a=worker.mirage_quality_set(True);assert layer.forward is candidate and a['enabled'] and a['hits']==dict(softcap=7)
 b=worker.mirage_quality_set(False);assert layer.forward.__func__ is LogitsProcessor.forward and not b['enabled']
 try:worker.mirage_quality_set(1)
 except ValueError:pass
 else:raise AssertionError('Nonboolean selector accepted')
 worker.vllm_config.compilation_config=SimpleNamespace(mode=CompilationMode.VLLM_COMPILE,cudagraph_mode=CUDAGraphMode.NONE)
 try:worker.mirage_quality_set(True)
 except ValueError:pass
 else:raise AssertionError('Compiled worker accepted')
finally:
 SoftcapMirageWorker.load_model=original;torch.cuda.synchronize=sync;torch.cuda.current_device=device
assert not torch.cuda.is_initialized()
print(json.dumps(dict(passed=True,native_forward_restored=True,actual_candidate_forward_selected=True,nonboolean_rejected=True,compiled_mode_rejected=True,CUDA_initialized=False)))
