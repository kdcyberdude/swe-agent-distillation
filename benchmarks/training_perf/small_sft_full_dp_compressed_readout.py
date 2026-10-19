"""Same fixed cost gate, plus allocation byte identity and one extra handle."""
from pathlib import Path

if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_full_dp_readout.py').read_text()
    edits = [
        ('small-sft70-full-dP-sm89-GPU-20261019-v1','small-sft70-full-dP-compressed-sm89-GPU-20261019-v1'),
        ('full-dP-sm89-GPU-v1','full-dP-compressed-sm89-GPU-v1'),
        ('full_dp_sm89_closed_v1.json','full_dp_compressed_sm89_closed_v1.json'),
        ("physical['verified_compressed_allocations']==6","physical['verified_compressed_allocations']==7"),
        ("        assert report['candidate']['DP_workspace_rows']==2048",
         "        assert report['candidate']['DP_workspace_rows']==2048\n"
         "        assert report['candidate']['full_dp_compressed'] and report['ordinary_DP_byte_identity']"),
    ]
    for before,after in edits:
        assert source.count(before)==1,before
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':compressed-dp','exec'))
