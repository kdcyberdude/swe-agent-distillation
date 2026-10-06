"""Fresh root-bound saved-source probe of the grounded v2 JSON normalization."""
from types import FunctionType, SimpleNamespace

import grounded_summary_probe_v1 as previous
import grounded_summary_compaction_v2 as grounded

class MemoryCapContext(previous.resum_context.ContextManager):
    def __init__(self, **kwargs):
        if kwargs.get("summary_max_tokens") != grounded.PROPOSAL_MAX_TOKENS:
            raise ValueError("Use --summary-cap 2048 for the proposal; rendered memory cap is 8192")
        super().__init__(**kwargs)
        self.grounded_memory_max_tokens = grounded.MEMORY_MAX_TOKENS


main = FunctionType(previous.main.__code__, {**previous.__dict__, "grounded": grounded,
    "resum_context": SimpleNamespace(ContextManager=MemoryCapContext)})

if __name__ == "__main__":
    main()
