"""CPU-testable explicit holder installation; no discovery, Torch or CUDA calls."""
from dataclasses import dataclass

@dataclass(frozen=True)
class FreshCaptureProof:
    math_compilation_complete: bool
    cuda_graph_capture_started: bool
    executable_cuda_graph_exists: bool
    original_kernel_and_binding_receipt: str
    request_epoch_receipt: str
    def validate(self):
        if not self.math_compilation_complete or self.cuda_graph_capture_started or self.executable_cuda_graph_exists:
            raise ValueError('Install only after math compilation and before fresh CUDA graph capture')
        if not self.original_kernel_and_binding_receipt or not self.request_epoch_receipt:
            raise ValueError('Actual loaded kernel/buffer/layer and request/epoch receipts required')

class Installation:
    """Replace the ACTUAL held bound method, once; never only module.call.

    Holder is discovered/proven externally (e.g. CompiledFxGraph.current_callable).
    A closure/cudagraph wrapper hiding this holder is an explicit missing binding,
    not permission to search and mutate arbitrary objects.
    """
    def __init__(self): self.used=False
    def install(self, holder, attribute, expected, replacement, proof):
        proof.validate()
        if self.used: raise ValueError('One-time installation already consumed')
        current=getattr(holder,attribute)
        if current is not expected: raise ValueError('Held native callable changed or wrong holder')
        if replacement.__self__ is not expected.__self__: raise ValueError('Original Runner instance required')
        if replacement.__func__.__globals__ is expected.__func__.__globals__: raise ValueError('Private globals required')
        self.used=True
        setattr(holder,attribute,replacement)
        if getattr(holder,attribute) is not replacement: raise ValueError('Installation did not reach actual holder')

class CopySink:
    """Callback retains owned destinations and scalar metadata, never sources.

    enqueue_owned_copy must enqueue synchronously on supplied native stream and
    must not retain the source Python Tensor. That backend is separately audited;
    this interface cannot prove an arbitrary Python callback honors the contract.
    No host once-counter may gate replayed CUDA-graph nodes.
    """
    def __init__(self, destinations, enqueue_owned_copy, epoch):
        epoch.validate();self.destinations=dict(destinations);self.enqueue_owned_copy=enqueue_owned_copy;self.epoch=epoch
    def __call__(self, identity, source, stream, rows):
        if rows != self.epoch.physical_rows: raise ValueError('Captured native physical rows changed')
        result=self.enqueue_owned_copy(self.destinations[identity],source,stream,self.epoch)
        if result is not None: raise ValueError('Copy backend must not return or export native Tensor references')
