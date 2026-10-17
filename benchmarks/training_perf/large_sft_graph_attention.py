"""Global query256 VJP replayed one independent KV group at a time.

The same represented contractions and query reduction order are retained.
Static inputs are contiguous copies, so GEMM layout/dispatch still needs CUDA
qualification. Only one natural document geometry is captured per provider.
"""
import inspect

try:
    from . import large_sft_fused_local_vjp as native
    from . import large_sft_joined_pack256_attention as packed
    from . import large_sft_batched_attention as lifecycle
except ImportError:
    import large_sft_fused_local_vjp as native
    import large_sft_joined_pack256_attention as packed
    import large_sft_batched_attention as lifecycle

LENGTHS = native.LENGTHS


def partitioned_vjp(torch, operation, q, k, v, incoming):
    groups = q.shape[1] // k.shape[1]
    result = tuple(torch.empty_like(x) for x in (q,k,v))
    for head in reversed(range(k.shape[1])):
        first,last = head*groups,(head+1)*groups
        values = operation(q[:,first:last],k[:,head:head+1],v[:,head:head+1],incoming[:,:,first:last])
        result[0][:,first:last].copy_(values[0])
        result[1][:,head:head+1].copy_(values[1])
        result[2][:,head:head+1].copy_(values[2])
    return result


class Replay:
    def __init__(self,torch,compute):
        self.torch,self.compute = torch,compute
        self.inputs = self.outputs = self.graph = self.geometry = None
        self.stats = dict(captures=0,replays=0,static_input_bytes=0,
                          static_output_bytes=0,layout='contiguous_private_copies')

    def __call__(self,q,k,v,incoming):
        tensors = (q,k,v,incoming)
        # Small singleton/sparse semantic checks use the exact same partition.
        if q.shape[2] < 32078:
            return self.compute(self.torch,q,k,v,None,incoming)
        geometry = tuple((tuple(x.shape),x.dtype,str(x.device)) for x in tensors)
        if self.graph is None:
            self.torch.cuda.synchronize()
            self.torch.cuda.empty_cache()
            self.geometry = geometry
            self.inputs = tuple(x.detach().clone(memory_format=self.torch.contiguous_format) for x in tensors)
            stream = self.torch.cuda.Stream()
            stream.wait_stream(self.torch.cuda.current_stream())
            with self.torch.cuda.stream(stream):
                for _ in range(2):
                    outputs = self.compute(self.torch,*self.inputs[:3],None,self.inputs[3])
                    del outputs
            self.torch.cuda.current_stream().wait_stream(stream)
            self.graph = self.torch.cuda.CUDAGraph()
            with self.torch.cuda.graph(self.graph,stream=stream):
                self.outputs = self.compute(self.torch,*self.inputs[:3],None,self.inputs[3])
            self.stats.update(captures=1,
                static_input_bytes=sum(x.numel()*x.element_size() for x in self.inputs),
                static_output_bytes=sum(x.numel()*x.element_size() for x in self.outputs))
        if self.geometry != geometry:
            raise ValueError('One bounded natural document geometry per graph provider')
        for target,source in zip(self.inputs,tensors):
            target.copy_(source)
        self.graph.replay()
        self.stats['replays'] += 1
        return self.outputs


def create(torch,*,enabled=False):
    if enabled is not True:
        raise ValueError('Explicit per-KV global CUDA-graph admission required')
    core = native.create(torch,enabled=True)
    original = core.vjp
    sibling = packed.create(torch,enabled=True)
    compute = inspect.getclosurevars(sibling.vjp).globals['_compute']
    replay = Replay(torch,compute)
    def vjp(q,k,v,incoming,window):
        if window is not None:
            return original(q,k,v,incoming,window)
        core.validate(q,k,v,incoming,window=window)
        with lifecycle._empty_fill(torch,core.flags),torch.no_grad():
            return partitioned_vjp(torch,replay,q,k,v,incoming)
    core.vjp = vjp
    core.current_eager_vjp = original
    core.graph_stats = replay.stats
    core.candidate_arithmetic = (
        'Native forward/local VJP; original global query256 dual-BF16 contractions '
        'and descending query accumulation; independent KV partitions, contiguous '
        'private graph operands, fresh nonaliasing caller gradients.')
    return core
