"""Bounded exact BF16 backward-weight residency for operation experiments.

Keep native prepared W4 forward, decoder, input VJP and ownership checks.
Retain explicitly selected decoded matrices until the original final stream
join. This prototype has no stage/model memory or performance admission.
"""
from contextlib import contextmanager
import inspect

try:
    from . import large_sft_marlin_resident_cache_v3 as parent
except ImportError:
    import large_sft_marlin_resident_cache_v3 as parent

identity=parent.parent.parent.identity


class Cache(parent.Cache):
    def __init__(self,owner,layers,cap_bytes,rank,*,selected_stems,resident_cap_bytes):
        selected=frozenset(selected_stems)
        assert selected and all(isinstance(stem,str) for stem in selected)
        shapes=[shape for (_,stem),shape in owner.shapes.items() if stem in selected]
        assert len(shapes)==len(selected),'Unknown or ambiguous selected checkpoint stem'
        payload=sum(2*n*k for n,k in shapes)
        assert type(resident_cap_bytes) is int and 0<payload<=resident_cap_bytes,'Decoded-weight byte cap before allocation'
        super().__init__(owner,layers,cap_bytes,rank)
        self.selected_stems=selected;self.resident_cap=resident_cap_bytes
        self.resident={};self.resident_bytes=self.resident_peak_bytes=0
        self.resident_hits=self.resident_misses=self.resident_released_bytes=0

    def decode(self,spec):
        if spec['stem'] not in self.selected_stems:return super().decode(spec)
        prepared=self(spec,self.owner.device)
        assert tuple(identity(t) for t in self.indices)==self.index_stamps
        key=(self.generation,spec['path'],spec['stem'],spec['layer'],tuple(spec['shape']),
            tuple(spec['group_stems']),tuple(spec['group_shape']),tuple(spec['output_slice']),
            tuple(identity(t) for t in prepared))
        if key in self.resident:
            weight,stamp=self.resident[key]
            assert identity(weight)==stamp,'Retained decoded weight mutated'
            self.resident_hits+=1
            return weight
        n,k=spec['shape'];size=2*n*k
        assert self.resident_bytes+size<=self.resident_cap,'Decoded-weight byte cap before decode'
        weight=super().decode(spec)
        assert weight.shape==(n,k) and weight.dtype==self.owner.torch.bfloat16
        assert weight.device==self.owner.device and weight.numel()*weight.element_size()==size
        assert weight.data_ptr() not in {t.data_ptr() for t in (*prepared,*self.indices)}
        self.resident[key]=weight,identity(weight)
        self.resident_bytes+=size;self.resident_peak_bytes=max(self.resident_peak_bytes,self.resident_bytes)
        self.resident_misses+=1
        return weight

    def release_resident_after_join(self):
        stream=self.owner.torch.cuda.current_stream(self.owner.device)
        assert stream.cuda_stream==self.stream and stream.query(),'Decoded weights require the original final stream join'
        for weight,stamp in self.resident.values():assert identity(weight)==stamp,'Retained decoded weight mutated'
        self.resident_released_bytes+=self.resident_bytes
        self.resident.clear();self.resident_bytes=0

    def report(self):
        return {**super().report(),'decoded_weight_residency':dict(selected_stems=sorted(self.selected_stems),
            cap_bytes=self.resident_cap,live_bytes=self.resident_bytes,peak_bytes=self.resident_peak_bytes,
            hits=self.resident_hits,misses=self.resident_misses,released_after_join_bytes=self.resident_released_bytes,
            stage_and_model_admitted=False)}


def binding_source():
    original=inspect.getsource(parent.original)
    before='        cache.values.clear();cache.bytes=0;cache.indices=None;cache.closed=True;cache.stats[\'restored\']=True'
    after='        cache.release_resident_after_join()\n'+before
    assert original.count(before)==1
    changed=original.replace(before,after,1)
    assert changed.replace(after,before,1)==original
    return changed


@contextmanager
def binding(policy,owner,layers,cap_bytes,*,rank,operation,selected_stems,resident_cap_bytes):
    parent.validate_operation(operation)
    def cache_factory(owner,layers,cap_bytes,rank):
        return Cache(owner,layers,cap_bytes,rank,selected_stems=selected_stems,resident_cap_bytes=resident_cap_bytes)
    scope={**parent.original.__globals__,'decoder':parent.decoder,'Cache':cache_factory}
    exec(compile(binding_source(),__file__+':release_only_after_original_final_join','exec'),scope)
    with scope['binding'](policy,owner,layers,cap_bytes,rank=rank,operation=operation) as cache:yield cache
