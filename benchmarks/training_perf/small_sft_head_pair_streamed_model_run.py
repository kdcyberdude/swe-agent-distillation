"""Same native-owner-primal training, releasing consumed partial gradient storage."""
from pathlib import Path

path = Path(__file__).with_name('small_sft_head_pair_model_run.py')
source = path.read_text()
before,after = 'import small_sft_head_pair_model as peer_model','import small_sft_head_pair_streamed_model as peer_model'
assert source.count(before) == 1
source = source.replace(before,after,1)
exec(compile(source,__file__+':streamed-native-primal-worker','exec'),globals())
