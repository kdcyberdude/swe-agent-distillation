"""Original bounded native cache, additionally recognizing the streamed global primal."""
import importlib.util,inspect,textwrap
from pathlib import Path
p=Path(__file__).resolve().parent.parent/'small_sft_attention_cache23.py'
s=importlib.util.spec_from_file_location('sft50_stream_cache_parent',p);parent=importlib.util.module_from_spec(s);s.loader.exec_module(parent)
source=textwrap.dedent(inspect.getsource(parent._context_factory))
before='operation = torch.ops.aten._efficient_attention_forward.default'
after='operations = (torch.ops.aten._efficient_attention_forward.default, torch.ops.small_sft.global_stream_forward.default)'
assert source.count(before)==1
source=source.replace(before,after).replace('op is not operation','op not in operations').replace('op is operation','op in operations')
namespace={**vars(parent)};exec(compile(source,__file__+':context','exec'),namespace)
parent._context_factory=namespace['_context_factory']
binding=parent.binding
_context_factory=parent._context_factory
