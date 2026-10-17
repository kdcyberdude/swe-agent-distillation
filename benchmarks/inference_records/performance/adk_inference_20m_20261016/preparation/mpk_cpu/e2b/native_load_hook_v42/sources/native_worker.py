"""Separate a forwarding load override from the V39 code-cache import."""
import os
from vllm.v1.worker.gpu_worker import Worker


class PassthroughWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        mode=os.environ.get('E2B_LOAD_MODE')
        if mode not in ('forward','codecache') or load_dummy_weights:
            raise ValueError('Only the bounded original native load controls')
        super().load_model(load_dummy_weights=load_dummy_weights)
        if mode=='codecache':
            from torch._inductor.codecache import PyCodeCache
            self._original_code_loader=PyCodeCache.load_by_key_path.__func__
