"""Configure native auxiliary outputs after original load, before profile/compile."""
from vllm.v1.worker.gpu_worker import Worker

class NativeFirstLayerWorker(Worker):
    def load_model(self,*,load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        runner=self.model_runner
        language=runner.model.language_model
        model=language.model
        if (not self.use_v2_model_runner or runner.speculative_config is not None
            or runner.use_aux_hidden_state_outputs or model.aux_hidden_state_layers
            or model.fast_prefill_enabled):
            raise ValueError('Exact nonspeculative dense native initial auxiliary configuration required')
        runner.model.set_aux_hidden_state_layers((0,1))
        runner.use_aux_hidden_state_outputs=True
