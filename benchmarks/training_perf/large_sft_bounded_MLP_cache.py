"""Deferred codec checks inside the admitted shared document-cache lifecycle.

Warm documents use the original codec and declare per-record capacities. Later
visits use bounded records and seal/check one group before the first decode.
All original host copies, record accounting and cursor formulas are retained.
CPU implementation only until the separate codec and decoder proofs pass.
"""
from types import FunctionType,MethodType,SimpleNamespace

try:
    from . import large_sft_shared_token_cache as parent
    from . import large_sft_bounded_lossless as bounded
except ImportError:
    import large_sft_shared_token_cache as parent
    import large_sft_bounded_lossless as bounded


def clone(function,codec):
    result=FunctionType(function.__code__,{**function.__globals__,'codec':codec},
        function.__name__,function.__defaults__,function.__closure__)
    result.__kwdefaults__=function.__kwdefaults__
    return result


class Cache(parent.Cache):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        if self.compressed_GPU_MLP and not hasattr(self.pool,'lossless_capacities'):
            self.pool.lossless_capacities={}
        self.group=None;self.codec_proof=None
        codec=SimpleNamespace(encode=self.encode_record,decode=self.decode_record)
        self.put=MethodType(clone(parent.Cache.put,codec),self)
        self._compressed_take=MethodType(clone(parent.parent.Cache.take,codec),self)

    def begin(self,total):
        assert self.group is None
        super().begin(total)
        self.codec_proof=None
        if not self.compressed_GPU_MLP:return
        tables=self.pool.lossless_capacities
        self.learning=self.document not in tables
        if self.learning:tables[self.document]={}
        self.capacities=tables[self.document]
        if not self.learning:
            assert set(self.capacities)==set(range(0,total,1024)),'Incomplete native warm capacity table'
            self.group=bounded.Group(self.torch,self.device)
        self.codec_proof=dict(native_warm_learning=self.learning,record_encodes=0,record_decodes=0,
            overflow_checks=0,passed_before_first_decode=False,all_groups_and_flags_released=False)

    def encode_record(self,torch,value):
        assert torch is self.torch and self.compressed_GPU_MLP
        start=(self.forward_cursor.position-1)//1024*1024
        assert 0<=start<self.total and self.forward_cursor.position==min(start+1024,self.total)
        n=value.numel();assert n==min(1024,self.total-start)*48384
        if self.learning:
            assert start not in self.capacities
            packed,metadata=bounded.native.encode(torch,value)
            self.capacities[start]=dict(values=n,shape=tuple(value.shape),native_escaped_blocks=metadata['escaped_blocks'],
                capacity=bounded.warm_capacity(metadata['escaped_blocks'],n//bounded.native.BLOCK))
        else:
            row=self.capacities[start]
            assert row['values']==n and row['shape']==tuple(value.shape),'Warm record shape changed'
            packed,metadata=self.group.encode(value,row['capacity'])
        self.codec_proof['record_encodes']+=1
        return packed,metadata

    def decode_record(self,torch,packed,metadata):
        assert torch is self.torch and self.compressed_GPU_MLP
        if self.learning:result=bounded.native.decode(torch,packed,metadata)
        else:
            assert metadata['group'] is self.group
            if self.group.state=='open':
                self.forward_cursor.finish()
                assert len(self.group.records)==self.codec_proof['record_encodes']==(self.total+1023)//1024
                self.group.check();self.codec_proof['overflow_checks']+=1
                self.codec_proof['passed_before_first_decode']=True
            result=bounded.decode(torch,packed,metadata)
        self.codec_proof['record_decodes']+=1
        return result

    def take(self,start):
        fields=self._compressed_take(start)
        self.pool.retire(self.leases[start]);del self.leases[start]
        return fields

    def finish(self):
        super().finish()
        if not self.compressed_GPU_MLP:return
        count=(self.total+1023)//1024
        assert self.codec_proof['record_encodes']==self.codec_proof['record_decodes']==count
        assert set(self.capacities)==set(range(0,self.total,1024))
        if self.group is not None:
            assert self.group.state=='passed' and self.codec_proof['overflow_checks']==1
            assert self.codec_proof['passed_before_first_decode'] and not self.encoded
            self.group.records.clear();self.group.overflow=None;self.group=None
        self.codec_proof['all_groups_and_flags_released']=True

    def report(self):
        original=super().report()
        if not self.compressed_GPU_MLP:return original
        return {**original,'bounded_lossless_codec':dict(self.codec_proof),
            'warm_record_capacities':{str(start):dict(row) for start,row in self.capacities.items()}}
