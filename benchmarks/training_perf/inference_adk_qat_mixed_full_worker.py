"""Pinned V2 native graph plan with unchanged uniform-decode graphs."""
from functools import wraps

from inference_adk_qat_graph_worker import GraphDispatchWorkerExtension
from inference_adk_qat_mixed_full import promote_mixed_graphs
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager

_NATIVE_INIT = CudaGraphManager._init_candidates


@wraps(_NATIVE_INIT)
def init_candidates(self):
    config = self.vllm_config
    if (self.cudagraph_mode != CUDAGraphMode.FULL_AND_PIECEWISE
            or self.decode_query_len != 1 or self.varlen_decode or self.ubatch_runner is not None
            or self.max_num_reqs != 128 or self.lora_capture_cases != [0]
            or config.speculative_config is not None or config.model_config.max_model_len != 32768
            or config.parallel_config.distributed_executor_backend != 'uni'
            or config.scheduler_config.max_num_batched_tokens != 8192
            or (config.parallel_config.tensor_parallel_size, config.parallel_config.pipeline_parallel_size) != (1, 1)
            or self.compilation_config.max_cudagraph_capture_size != 256):
        raise ValueError('Mixed FULL witness requires the pinned native32K/QAT/uni/TP1/PP1/128/256 graph contract')
    result = _NATIVE_INIT(self)
    promote_mixed_graphs(self, CUDAGraphMode.FULL, CUDAGraphMode.PIECEWISE)
    return result


CudaGraphManager._init_candidates = init_candidates


class MixedFullWorkerExtension(GraphDispatchWorkerExtension):
    pass
