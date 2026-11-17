"""Retained experiment: lossless saved-tensor CPU placement only."""
import importlib.util
from pathlib import Path
import torch
worker=Path('/alex/gemma_swe_artifacts/e4b_distillation_20261106/sources/e4b_distill.py')
spec=importlib.util.spec_from_file_location('distill_pinned',worker)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
original=module.masked_loss_sum
def offload_loss(*args,**kwargs):
 with torch.autograd.graph.save_on_cpu(pin_memory=True):
  return original(*args,**kwargs)
module.masked_loss_sum=offload_loss
module.main()
