"""Same tested lifecycle/SAC/shared-arena router, keeping every native owner primal."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_head_pair_model.py')
source = path.read_text()
edits = [
    ('from small_sft_head_pair_replay import HeadPair','from small_sft_head_pair_backward import HeadPair'),
    ("head_pair='current_QKV_backward_shared_slot'","head_pair='native_primal_peer_VJP_shared_slot'"),
]
for before,after in edits:
    assert source.count(before) == 1
    source = source.replace(before,after,1)
exec(compile(source,__file__+':native-primal-router','exec'),globals())
