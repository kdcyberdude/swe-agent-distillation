"""Prospective global query-prefix/head grouping; same BF16/FP32 contractions."""
from pathlib import Path
source=Path(__file__).with_name('small_sft50_stream_attention.py').read_text()
source=source.replace('    assert enabled is True and tile==64','    assert enabled is True\n    groups,chunk={64:(1,1024),32:(2,1024),16:(1,2048),8:(2,2048),4:(1,512)}[tile]')
before="    source=textwrap.dedent(inspect.getsource(score.create))"
after="""    source=textwrap.dedent(inspect.getsource(score.create))
    source=source.replace('group_heads = 1','group_heads = '+str(groups)).replace('range(0,length,1024)','range(0,length,'+str(chunk)+')').replace('min(start+1024,length)','min(start+'+str(chunk)+',length)')"""
assert source.count(before)==1;source=source.replace(before,after)
exec(compile(source,__file__,'exec'))
