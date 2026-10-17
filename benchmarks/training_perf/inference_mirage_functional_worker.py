"""Eager native/softcap selector for paired Gemma31B functional evidence."""
import types

import torch
from vllm.model_executor.layers.logits_processor import LogitsProcessor

from inference_mirage_quality_worker import require_eager
from inference_mirage_softcap_adk_worker import SoftcapMirageWorker


class SoftcapFunctionalWorker(SoftcapMirageWorker):
    def load_model(self,*,load_dummy_weights=False):
        require_eager(self)
        super().load_model(load_dummy_weights=load_dummy_weights)
        states={s['key'] for s in self.mirage_states};self.functional_methods=[]
        for name,layer in self.get_model().named_modules():
            if name in states:
                original=types.MethodType(LogitsProcessor.forward,layer)
                self.functional_methods.append((layer,original,layer.forward));layer.forward=original
        self.mirage_quality_enabled=False

    def mirage_quality_set(self,enabled):
        require_eager(self)
        if type(enabled) is not bool:raise ValueError('Require explicit boolean selector')
        torch.cuda.synchronize()
        for layer,native,candidate in self.functional_methods:layer.forward=candidate if enabled else native
        self.mirage_quality_enabled=enabled
        return dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,worker_class=type(self).__name__,enabled=enabled,
            hits={'softcap':self.mirage_kernel.hits(torch.cuda.current_device())} if self.functional_methods else {})
