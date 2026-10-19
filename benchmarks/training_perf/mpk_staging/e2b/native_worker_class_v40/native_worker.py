"""An explicit native worker class with no execution or allocation overrides."""
from vllm.v1.worker.gpu_worker import Worker


class PassthroughWorker(Worker):
    pass
