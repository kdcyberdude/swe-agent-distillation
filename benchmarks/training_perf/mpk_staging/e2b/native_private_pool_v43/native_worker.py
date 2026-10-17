"""Original worker with post-load compiler-wrapper observation only."""
import json
import os
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker


class NativeBoundaryWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        if load_dummy_weights:
            raise ValueError('Original E2B checkpoint required')
        from observer import Capture
        self._native_boundary = Capture(self, json.loads(Path(os.environ['E2B_BOUNDARY_INVENTORY']).read_text()))

    def boundary_arm(self):
        self._native_boundary.arm()
        return {'armed': True}

    def boundary_take(self, position, count):
        return self._native_boundary.take(position, count)
