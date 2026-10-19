"""Read loaded native layer boundaries through a string-method worker RPC."""
import os


class PartitionWitness:
    def gemma31b_partition_witness(self):
        parallel=self.vllm_config.parallel_config
        if (parallel.tensor_parallel_size,parallel.pipeline_parallel_size,parallel.data_parallel_size)!=(1,6,1):
            raise ValueError('Witness requires the original TP1/PP6/DP1 mapping')
        models=[m for m in self.model_runner.get_model().modules() if type(m).__name__=='Gemma4Model']
        if len(models)!=1:raise ValueError('Expected one loaded native Gemma4Model')
        model=models[0]
        actual=[i for i,layer in enumerate(model.layers) if type(layer).__name__!='PPMissingLayer']
        return dict(worker_rank=self.rank,start_layer=model.start_layer,end_layer=model.end_layer,
            actual_layer_indices=actual,full_attention_indices=[i for i in actual if model.config.layer_types[i]=='full_attention'],
            partition_env=os.environ.get('VLLM_PP_LAYER_PARTITION'),scope='Read-only loaded module metadata; no model invocation or tensor mutation.')
