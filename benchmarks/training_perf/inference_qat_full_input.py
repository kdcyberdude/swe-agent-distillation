"""Unqualified TP2 QAT projection experiment; native full-K dots, no partial sum."""
import torch
from vllm.distributed import tensor_model_parallel_all_gather
from vllm.model_executor.layers.linear import ColumnParallelLinear


class FullInputParallelLinear(ColumnParallelLinear):
    def __init__(self,input_size,output_size,bias=True,input_is_parallel=True,
                 skip_bias_add=False,params_dtype=None,reduce_results=True,
                 quant_config=None,prefix='',*,return_bias=True,disable_tp=False):
        if (bias or skip_bias_add or not input_is_parallel or not reduce_results or disable_tp or
                quant_config is None or params_dtype not in (None,torch.bfloat16) or
                output_size!=5376 or input_size not in (8192,16384,21504) or
                not prefix.endswith(('.mlp.down_proj','.self_attn.o_proj'))):
            raise ValueError('Only original bias-free Gemma31B TP2 QAT projections are eligible')
        super().__init__(input_size,output_size,bias=False,gather_output=True,
            params_dtype=params_dtype,quant_config=quant_config,prefix=prefix,return_bias=return_bias)
        if self.tp_size!=2:raise ValueError('Only two-way tensor parallelism is eligible')
        self.input_is_parallel=True
        self.reduce_results=True

    def forward(self,input_):
        if input_.ndim!=2 or input_.shape[-1]*2!=self.input_size or input_.dtype!=torch.bfloat16:
            raise ValueError('Require both complete original BF16 input partitions')
        # The native column loader shards original output rows and their scales.
        # Each GEMM sees the entire contraction dimension; native all-gather
        # concatenates complete output rows instead of summing BF16 partial dots.
        full=tensor_model_parallel_all_gather(input_)
        return super().forward(full)
