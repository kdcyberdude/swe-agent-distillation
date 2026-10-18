"""Reuse both original resource gates for one M64N64 operand-lifetime change."""
import inspect
from pathlib import Path

import small_sft_gluon_shared_n32_cpu as base

original = inspect.getsource(base.offline)
edits = [
    ('small_sft_gluon_shared_n32','small_sft_gluon_shared_key_first',2),
    ("        ('len(mma)/32','len(mma)*2/64'),",
     "        ('len(mma)==128','len(mma)==256'),\n        ('len(mma)/32','len(mma)/64'),",1),
    ('warpsPerCTA = [4, 2]','warpsPerCTA = [2, 4]',1),
    ('shared_M64_N32_QK4x2_PV1x8','shared_M64_N64_key_first_QK2x4_PV1x8',1),
    ('One M64N32W8 shared-Q QK4x2/PV1x8 candidate;128 static MMA per32keys equals original256 per64keys',
     'One M64N64W8 shared-Q key-first candidate; original256 static MMA per64keys and unchanged equations',1),
    ('MMA_by_product_per_32_keys','MMA_by_product_per_64_keys',1),
    ('counts==dict(QK=64,PV=64,unclassified=0)','counts==dict(QK=128,PV=128,unclassified=0)',1),
]
source = original
for before,after,count in edits:
    assert source.count(before)==count,before
    source = source.replace(before,after)
inverse = source
for before,after,count in reversed(edits):
    assert inverse.count(after)==count,after
    inverse = inverse.replace(after,before)
assert inverse==original

if __name__=='__main__':
    main = Path(__file__).with_name('small_sft_gluon_shared_native_pv_cpu.py').read_text()
    start,end = main.index('def offline(output):'),main.index("if __name__=='__main__':")
    main = main[:start]+source+'\n\n'+main[end:]
    main = main.replace('test_small_sft_gluon_shared_native_pv.py','test_small_sft_gluon_shared_key_first.py')
    exec(compile(main,__file__+':CPU','exec'))
