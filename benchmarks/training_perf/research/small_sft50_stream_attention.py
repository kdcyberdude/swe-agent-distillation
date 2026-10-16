"""BF16/FP32 streamed D512 primal with existing BF16/FP32 score-packed VJP."""
import importlib.util,inspect,textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent

def load(path,name):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

def create(torch,*,enabled=False,tile=64):
    assert enabled is True and tile==64
    stream=load(HERE/'small_sft50_bf16_stream_forward.py','sft50_stream_primal')
    parent=load(HERE.parent/'small_sft_bmm_attention.py','sft50_stream_parent')
    source=textwrap.dedent(inspect.getsource(parent.create))
    before='''output, lse, *_ = torch.ops.aten._efficient_attention_forward(
                query, key, value, None, None, None, None, None, 0., 1, True, scale=1.)'''
    assert source.count(before)==1
    namespace={**vars(parent),'_stream_forward':stream.forward}
    exec(compile(source.replace(before,'output, lse = _stream_forward(torch, query, key, value, tile=64, columns=64, warps=8)'),__file__+':primal','exec'),namespace)
    # Preserve the canonical custom-op backward schema and its owning namespace.
    parent.create=namespace['create']
    score=load(HERE.parent/'small_sft_score_attention.py','sft50_stream_score')
    source=textwrap.dedent(inspect.getsource(score.create))
    before='''path = Path(__file__).with_name('small_sft_bmm_attention.py')
    spec = importlib.util.spec_from_file_location('small_sft_score_parent', path)
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)'''
    assert source.count(before)==1
    scope={**vars(score),'_stream_parent':parent}
    exec(compile(source.replace(before,'parent = _stream_parent'),__file__+':score','exec'),scope)
    # _backward_operator uses the parent module's globals, not the copied create scope.
    return scope['create'](torch,enabled=True)
