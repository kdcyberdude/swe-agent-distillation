"""Opt-in token stages with integer-only compressed device MLP records.

Root/O storage and copies remain raw; host MLP layers are unchanged. Device
MLP records reuse the existing lossless BF16 codec and release each block after
reverse replay. No model formulas, native contractions or gradients change.
"""
import inspect
import textwrap
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_lossless_boundary as codec
    from . import large_sft_token_values as values
    from . import large_sft_token_pipeline_layers as parent
except ImportError:
    import large_sft_lossless_boundary as codec
    import large_sft_token_values as values
    import large_sft_token_pipeline_layers as parent

BEFORE="    self.gpu=(torch.empty(capacity*sum(width for _,width in MLP),device=device,dtype=torch.bfloat16)\n        if GPU_MLP else None)"
AFTER='    self.gpu=None'


def constructor_source():
    return parent.stage.fast.local.attention.replace(textwrap.dedent(inspect.getsource(values.Cache.__init__)),[
        (BEFORE,AFTER,1),
    ])


_scope=dict(vars(values))
exec(compile(constructor_source(),__file__+':no_raw_GPU_allocation','exec'),_scope)
_initialize_cache=_scope['__init__']


class Cache(values.Cache):
    def __init__(self,torch,device,stream,*,GPU_MLP=False,capacity=32212):
        _initialize_cache(self,torch,device,stream,GPU_MLP=GPU_MLP,capacity=capacity)
        self.compressed_GPU_MLP=GPU_MLP;self.encoded={};self.bytes=self.peak_bytes=0
        self.encodes=self.decodes=0

    def begin(self,total):
        assert not self.encoded and self.bytes==0
        super().begin(total)
        self.peak_bytes=self.encodes=self.decodes=0

    def put(self,start,fields):
        assert start not in self.encoded
        super().put(start,fields)
        if not self.compressed_GPU_MLP:return
        try:
            payload=values.pack(self.torch,fields,values.MLP,fields['root'].shape[1])
            packed,metadata=codec.encode(self.torch,payload)
            self.encoded[start]=(packed,metadata);self.bytes+=packed.numel()
            self.peak_bytes=max(self.peak_bytes,self.bytes);self.encodes+=1
        except BaseException:
            self.forward_cursor.failed=True;raise

    def take(self,start):
        if self.compressed_GPU_MLP:assert start in self.encoded
        fields=super().take(start)
        if not self.compressed_GPU_MLP:return fields
        try:
            packed,metadata=self.encoded[start]
            packed.record_stream(self.torch.cuda.current_stream(self.device))
            payload=codec.decode(self.torch,packed,metadata)
            fields.update(values.unpack(payload,values.MLP,fields['root'].shape[1]))
            del self.encoded[start];self.bytes-=packed.numel();self.decodes+=1
            return fields
        except BaseException:
            self.backward_cursor.failed=True;raise

    def finish(self):
        super().finish()
        assert not self.encoded and self.bytes==0
        assert self.encodes==self.decodes==(self.puts if self.compressed_GPU_MLP else 0)

    def report(self):
        return {**super().report(),'raw_BF16':not self.compressed_GPU_MLP,'raw_host_BF16':True,
            'lossless_GPU_MLP':self.compressed_GPU_MLP,'MLP_codec_encodes':self.encodes,'MLP_codec_decodes':self.decodes,
            'GPU_MLP_encoded_remaining_bytes':self.bytes,'GPU_MLP_encoded_remaining_blocks':len(self.encoded),
            'peak_GPU_MLP_encoded_bytes':self.peak_bytes,'floating_point_cache_arithmetic_changed':False}


def layer_class(global_attention):
    original=parent.GlobalLayer if global_attention else parent.LocalLayer
    function=original.__init__
    fields=SimpleNamespace(**{**vars(values),'Cache':Cache})
    initialize=FunctionType(function.__code__,{**function.__globals__,'values':fields},'__init__',
        function.__defaults__,function.__closure__)
    initialize.__kwdefaults__=function.__kwdefaults__
    return type('GlobalLayer' if global_attention else 'LocalLayer',(original,),dict(__init__=initialize))


LocalLayer=layer_class(False);GlobalLayer=layer_class(True)
_initialize_stage=FunctionType(parent.Stage.__init__.__code__,{**parent.Stage.__init__.__globals__,
    'LocalLayer':LocalLayer,'GlobalLayer':GlobalLayer},'__init__')


class Stage(parent.Stage):
    def __init__(self,torch,policy,indices,native,total,position_embeddings,GPU_MLP=None):
        _initialize_stage(self,torch,policy,indices,native,total,position_embeddings,
            GPU_MLP=indices if GPU_MLP is None else GPU_MLP)
