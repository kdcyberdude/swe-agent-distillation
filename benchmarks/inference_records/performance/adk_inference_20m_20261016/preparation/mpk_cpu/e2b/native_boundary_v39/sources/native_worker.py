"""Same native worker with no observer or identical allocations without hooks."""
import json
import os
from pathlib import Path
from vllm.v1.worker.gpu_worker import Worker


class NativeBoundaryWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        mode = os.environ.get('E2B_ALLOCATION_MODE')
        if mode not in ('none', 'allocation_only'):
            raise ValueError('Only the two bounded native allocation controls')
        if load_dummy_weights:
            raise ValueError('Original E2B checkpoint required')
        super().load_model(load_dummy_weights=load_dummy_weights)
        from torch._inductor.codecache import PyCodeCache
        self._original_code_loader = PyCodeCache.load_by_key_path.__func__
        self._allocation_mode = mode
        self._native_boundary = None
        if mode == 'allocation_only':
            from observer import Capture
            self._native_boundary = Capture(self, json.loads(Path(os.environ['E2B_BOUNDARY_INVENTORY']).read_text()), install=False)

    def boundary_arm(self):
        if self._native_boundary is not None:
            self._native_boundary.arm()
        return {'mode': self._allocation_mode}

    def allocation_identity(self):
        from torch._inductor.codecache import PyCodeCache
        tensors = []; counts = []; callbacks = 0; captured = False
        if self._native_boundary is not None:
            capture = self._native_boundary
            tensors.append(capture.epoch)
            for row in capture.rows.values():
                tensors.extend(row[name] for name in ('value', 'count', 'epoch', 'position'))
                counts.append(int(row['count'].item()))
                callbacks += row['armed_host_calls']; captured |= row['captured']
        return dict(mode=self._allocation_mode, buffer_count=len(tensors),
            allocation_bytes=sum(t.numel() * t.element_size() for t in tensors),
            loader_unchanged=PyCodeCache.load_by_key_path.__func__ is self._original_code_loader,
            native_hooked_modules=sum(bool(getattr(m, '_native_boundary_installed', False)) for m in PyCodeCache.modules),
            copy_counts=counts, host_callbacks=callbacks, graph_capture_seen=captured)
