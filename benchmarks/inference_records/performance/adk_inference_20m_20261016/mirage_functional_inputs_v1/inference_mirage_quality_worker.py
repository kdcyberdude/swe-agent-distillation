"""Eager-only native/Mirage selectors for matched functional-quality runs."""
import torch
from vllm.config import CompilationMode,CUDAGraphMode

from inference_mirage_adk_worker import MirageWorker
from inference_mirage_fp8_adk_worker import QwenMirageWorker


def require_eager(worker):
    config=worker.vllm_config.compilation_config
    if (not worker.model_config.enforce_eager or config.mode!=CompilationMode.NONE or
            config.cudagraph_mode!=CUDAGraphMode.NONE):
        raise ValueError('Quality selectors require eager execution without compiled or captured graphs')


class QwenMirageQualityWorker(QwenMirageWorker):
    def load_model(self,*,load_dummy_weights=False):
        require_eager(self)
        self.mirage_quality_enabled=False
        super().load_model(load_dummy_weights=load_dummy_weights)

    def fp8_mm(self,a,w,sa,sb,block_size,output_dtype=torch.float16):
        if not self.mirage_quality_enabled:
            return self.mirage_native(a,w,sa,sb,block_size,output_dtype)
        return super().fp8_mm(a,w,sa,sb,block_size,output_dtype)

    def mirage_quality_set(self,enabled):
        require_eager(self)
        if type(enabled) is not bool:raise ValueError('Use an explicit boolean selector')
        torch.cuda.synchronize()
        self.mirage_quality_enabled=enabled
        return dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,
            worker_class=type(self).__name__,enabled=enabled,
            hits={s['key']:int(s['hits'].item()) for s in self.mirage_states})


class GemmaMirageQualityWorker(MirageWorker):
    def load_model(self,*,load_dummy_weights=False):
        require_eager(self)
        super().load_model(load_dummy_weights=load_dummy_weights)
        self.mirage_quality_methods={s['key']:s['layer'].quant_method for s in self.mirage_states}
        for state in self.mirage_states:state['layer'].quant_method=state['native']
        self.mirage_quality_enabled=False

    def mirage_quality_set(self,enabled):
        require_eager(self)
        if type(enabled) is not bool:raise ValueError('Use an explicit boolean selector')
        torch.cuda.synchronize()
        for state in self.mirage_states:
            state['layer'].quant_method=self.mirage_quality_methods[state['key']] if enabled else state['native']
        self.mirage_quality_enabled=enabled
        return dict(uuid=self.mirage_uuid,rank=self.parallel_config.rank,
            worker_class=type(self).__name__,enabled=enabled,
            hits={str(key):value.hits(torch.cuda.current_device()) for key,value in self.mirage_libraries.items()})
