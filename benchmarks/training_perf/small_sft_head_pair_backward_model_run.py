"""Current native SFT primals with one-head peer VJPs and no model exports."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_head_pair_model_run.py')
source = path.read_text()
before,after = 'import small_sft_head_pair_model as peer_model','import small_sft_head_pair_backward_model as peer_model'
assert source.count(before) == 1
source = source.replace(before,after,1)
exec(compile(source,__file__+':native-primal-worker','exec'),globals())
