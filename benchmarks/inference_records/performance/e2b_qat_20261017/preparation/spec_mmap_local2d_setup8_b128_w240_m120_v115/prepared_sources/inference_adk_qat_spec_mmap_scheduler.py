"""Store the validated speculative-position ledger in preallocated extents."""
from inference_adk_qat_mmap_scheduler import MmapJSONL
from inference_adk_qat_spec_scheduler import SpecObservedScheduler


class MmapSpecObservedScheduler(SpecObservedScheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        path = self._spec_log.name
        self._spec_log.close()
        self._spec_log = MmapJSONL(path)
