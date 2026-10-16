"""Prospective BF16/FP32 causal D512 primal with streamed QK operands."""
from pathlib import Path
source=Path(__file__).with_name('small_sft50_stream_forward.py').read_text()
source=source.replace('score=score+tl.dot(q,k,out_dtype=tl.float16).to(tl.float32)','score=tl.dot(q,k,score)')
source=source.replace('''        partial=tl.dot(probability.to(tl.float16),value,out_dtype=tl.float16).to(tl.float32)
        numerator=numerator*alpha[:,None]+partial''','''        numerator=tl.dot(probability.to(tl.bfloat16),value,numerator*alpha[:,None])''')
source=source.replace('q16=q.half();k16=k[:,:,:1].half().expand(-1,-1,8,-1);v16=v[:,:,:1].half().expand(-1,-1,8,-1)','q16=q;k16=k;v16=v')
exec(compile(source,__file__+':bf16_stream','exec'))
