"""Retained32K bracket for the conditionally admitted M32N32W4 primal."""
from pathlib import Path

if __name__=='__main__':
    original = Path(__file__).with_name('small_sft_gluon_shared_n32_probe.py').read_text()
    edits = [
        ('import small_sft_gluon_shared_n32 as implementation','import small_sft_gluon_two_blocks as implementation'),
        ("'shared_n32'","'two_blocks'"),
        ('(64,32,8,512,False)','(32,32,4,512,False)'),
        ('gluon-shared-N32-CPU-v2/offline','gluon-two-blocks-finish-CPU-v2/offline'),
        ('    assert resources==dict(registers=254,spills=0,shared_bytes=73728)',
         '    # Join actual resources to the per-architecture CPU proof below.'),
        ("    assert proof['eligible_for_GPU'] and proof['original_MMA_work_preserved']",
         "    assert proof['eligible_for_GPU'] and proof['original_MMA_work_preserved']\n"
         "    assert proof['two_blocks_fit_register_shared_budgets'] and proof['normalized_warp_MMA_per64query64keys']==2048\n"
         "    assert resources['registers']==proof['registers']<=255 and resources['shared_bytes']==proof['shared_bytes']\n"
         "    from small_sft_ptx_launch import block_shape\n"
         "    assert block_shape((output/'candidate.ptx').read_text())==('reqntid',(128,1,1))\n"
         "    if proof['stack_bytes']==0:assert resources['spills']==0\n"
         "    same_binary=report['cases']['two_blocks']['cubin_sha256']==hashlib.sha256((offline/'forward.cubin').read_bytes()).hexdigest()\n"
         "    assert same_binary or (proof['stack_bytes']==0 and resources['spills']==0)"),
        ('Actual JIT resources match admitted254regs/0spills/72KiB, original12GiB/noOOMretry gates.',
         'Actual JIT resources match per-architecture CPU proof, with128threads and conditional two-block register/shared capacity. Original12GiB/noOOMretry gates. Budget fit is not measured occupancy.'),
    ]
    source = original
    for before,after in edits:
        assert source.count(before)>=1,before
        source = source.replace(before,after)
    inverse = source
    for before,after in reversed(edits):inverse = inverse.replace(after,before)
    assert inverse==original
    exec(compile(source,__file__+':probe','exec'))
