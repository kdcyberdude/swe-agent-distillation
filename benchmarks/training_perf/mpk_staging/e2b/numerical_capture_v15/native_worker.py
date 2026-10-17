"""Private observed native worker; selected only by a newly admitted candidate."""
from vllm.v1.worker.gpu_worker import Worker

class E2BObservedWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        if load_dummy_weights:raise ValueError('original E2B weights required')
        from early_observer import install
        install(self)
