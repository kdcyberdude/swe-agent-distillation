"""One no-CUDA M32N32W4 resource check, including conditional two-block capacity."""
import inspect
from pathlib import Path

import small_sft_gluon_shared_n32_cpu as base

original = inspect.getsource(base.offline)
edits = [
    ('small_sft_gluon_shared_n32','small_sft_gluon_two_blocks',2),
    ("        ('len(mma)/32','len(mma)*2/64'),",
     "        ('num_warps=8,num_stages=1','num_warps=4,num_stages=1'),",1),
    ('warpsPerCTA = [4, 2]','warpsPerCTA = [2, 2]',1),
    ('warpsPerCTA = [1, 8]','warpsPerCTA = [1, 4]',1),
    ('shared_M64_N32_QK4x2_PV1x8','shared_M32_N32_W4_QK2x2_PV1x4',1),
    ('One M64N32W8 shared-Q QK4x2/PV1x8 candidate;128 static MMA per32keys equals original256 per64keys',
     'One M32N32W4 shared-Q QK2x2/PV1x4 candidate;128 static MMA per32query32keys at4warps equals original2048warp-MMA per64query64keys',1),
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
before = "        row['eligible_for_GPU'] &= row['original_MMA_work_preserved']"
after = before+'''
        actual_ptx=(output/f"sm{row['arch']}"/'forward.ptx').read_text()
        from small_sft_ptx_launch import block_shape
        assert block_shape(actual_ptx)==('reqntid',(128,1,1))
        row['threads_per_CTA']=128
        row['normalized_warp_MMA_per64query64keys']=row['static_MMA_sites']*4*2*2
        row['two_blocks_register_bytes_bound']=2*((row['registers']+7)//8*8)*128*4
        row['two_blocks_shared_bytes']=2*row['shared_bytes']
        row['two_blocks_fit_register_shared_budgets']=(row['two_blocks_register_bytes_bound']<=65536*4 and row['two_blocks_shared_bytes']<=101376)
        row['eligible_for_GPU'] &= row['two_blocks_fit_register_shared_budgets'] and row['normalized_warp_MMA_per64query64keys']==2048
'''
assert source.count(before)==1
source = source.replace(before,after,1)

if __name__=='__main__':
    main = Path(__file__).with_name('small_sft_gluon_shared_native_pv_cpu.py').read_text()
    start,end = main.index('def offline(output):'),main.index("if __name__=='__main__':")
    main = main[:start]+source+'\n\n'+main[end:]
    main = main.replace('test_small_sft_gluon_shared_native_pv.py','test_small_sft_gluon_two_blocks.py')
    exec(compile(main,__file__+':CPU','exec'))
