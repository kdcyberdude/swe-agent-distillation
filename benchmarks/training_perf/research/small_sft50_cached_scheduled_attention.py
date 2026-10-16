"""Same BF16/FP32 streamed primal exposed as an opaque selective-checkpoint operation."""
from pathlib import Path
source=Path(__file__).with_name('small_sft50_stream_attention.py').read_text()
source=source.replace('    source=textwrap.dedent(inspect.getsource(score.create))',"    source=textwrap.dedent(inspect.getsource(score.create))\n    groups=2 if torch.cuda.get_device_capability()[0]==8 else 1\n    source=source.replace('group_heads = 1','group_heads = '+str(groups)).replace('range(0,length,1024)','range(0,length,2048)').replace('min(start+1024,length)','min(start+2048,length)')")
before="    parent=load(HERE.parent/'small_sft_bmm_attention.py','sft50_stream_parent')"
after="""    def primal(query,key,value):
        return stream.forward(torch,query,key,value,tile=64,columns=64,warps=8)
    primal=torch.library.custom_op('small_sft::global_stream_forward',primal,mutates_args=(),
        schema='(Tensor query, Tensor key, Tensor value) -> (Tensor, Tensor)')
    def cached_primal(torch,query,key,value,**kwargs):return primal(query,key,value)
    parent=load(HERE.parent/'small_sft_bmm_attention.py','sft50_stream_parent')"""
assert source.count(before)==1;source=source.replace(before,after).replace("'_stream_forward':stream.forward","'_stream_forward':cached_primal")
exec(compile(source,__file__,'exec'))
