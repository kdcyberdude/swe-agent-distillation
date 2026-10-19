"""Static aliased K/V storage around unchanged high-PDS token attention.

Only the K/V constructor and physical-page lifetime hooks change. Query256
math, FP32 derivative storage and the independent full control stay intact.
This implementation is CPU-screened until explicit GPU proofs are admitted.
"""
import inspect
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_static_KV_alias as alias
    from . import large_sft_padded_global_frame as padded
except ImportError:
    import large_sft_static_KV_alias as alias
    import large_sft_padded_global_frame as padded

high=padded.high
original=padded.original


class Site:
    def __init__(self,torch,mapping):
        from cuda.bindings import driver
        self.torch=torch;self.pages=alias.Pages(driver,mapping);self.ledger=alias.Replay(mapping)
        self.setup_calls=len(self.pages.calls);self.pages.phase='attention'

    def begin(self):self.ledger.begin()

    def values(self,frame,torch,total,device,document):
        assert torch is self.torch and total==alias.TOTALS[document]
        assert device==torch.device('cuda',torch.cuda.current_device())
        frame.alias_site=self;frame.alias_document=document
        all_heads=self.pages.tensor(torch,document).view(torch.bfloat16)
        return all_heads[:4,:total].unsqueeze(0),all_heads[4:,:total].unsqueeze(0)

    def report(self):
        ledger=self.ledger
        assert len(self.pages.calls)==self.setup_calls,'Mapping API called during attention'
        return dict(cycle=ledger.cycle,acquires=ledger.acquires,releases=ledger.releases,
            stream_ordered_reuses=ledger.reuses,pending_read_reuses=ledger.pending_reuses,
            peak_live_page_bundles=ledger.peak,live_page_bundles=len(ledger.live),
            physical_bytes=self.pages.physical_bytes,rolling_mapping_API_calls=0)

    def close(self):
        assert not self.ledger.live and self.ledger.mode==['closed']*3
        self.pages.close(list(self.ledger.retired.values()))


def constructor_source():
    source=textwrap.dedent(inspect.getsource(original.__init__))
    replacement='    self.k,self.v=_alias_KV(self,torch,total,device)\n'
    assert source.count(padded.BEFORE)==1
    changed=source.replace(padded.BEFORE,replacement,1)
    assert changed.replace(replacement,padded.BEFORE,1)==source
    return changed


def frame_class(site,document):
    def values(frame,torch,total,device):return site.values(frame,torch,total,device,document)
    scope={**original.__init__.__globals__,'_alias_KV':values}
    exec(compile(constructor_source(),__file__+':static_alias_constructor','exec'),scope)

    class Frame(original):
        __init__=scope['__init__']

        def forward(self,q,k,v,start):
            stream=self.torch.cuda.current_stream(self.device)
            self.alias_site.ledger.write(self.alias_document,start,start+q.shape[2],stream)
            return super().forward(q,k,v,start)

        def begin_backward(self):
            self.alias_site.ledger.begin_backward(self.alias_document)
            return super().begin_backward()

        def backward(self,q,incoming,start):
            end=start+q.shape[2];ledger=self.alias_site.ledger;document=self.alias_document
            ledger.read(document,start,end)
            result=super().backward(q,incoming,start)
            # Every K/V-reading kernel has been enqueued before this event.
            # A new owner waits for it before overwriting an aliased page.
            done=self.torch.cuda.Event();done.record(self.torch.cuda.current_stream(self.device))
            ledger.retire(document,start,end,done)
            if start==0:ledger.finish(document)
            return result

        def release_alias_views(self):
            self.forward_cursor.finish();self.backward_cursor.finish()
            assert self.alias_site.ledger.mode[self.alias_document]=='closed'
            self.k=self.v=None

    return Frame


def provider(layer,torch,total,device):
    attention=SimpleNamespace(**{**vars(high.global_layer.attention),
        'Frame':frame_class(layer.alias_site,layer.alias_document)})
    factory=FunctionType(high._provider.__code__,{**high._provider.__globals__,'attention':attention},'provider')
    _,frame=factory(layer,torch,total,device)
    return high.single.create(torch,enabled=True),frame
