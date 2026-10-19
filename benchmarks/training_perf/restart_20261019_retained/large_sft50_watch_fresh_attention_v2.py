"""Unchanged quiet watcher for the source-alias-corrected v2 admission."""
from pathlib import Path

original=Path(__file__).with_name('large_sft50_watch_fresh_attention_v1.py').read_text()
changed=original.replace('large-sft50-fresh-attention-20261019-v1','large-sft50-fresh-attention-20261019-v2')
for before,after in (('fresh_attention_reader_v1.log','fresh_attention_reader_v2.log'),
    ('fresh_attention_readout_v1.json','fresh_attention_readout_v2.json'),('fresh_attention_completion_v1.json','fresh_attention_completion_v2.json'),
    ('fresh_attention_watcher_v1.json','fresh_attention_watcher_v2.json')):
    assert changed.count(before)==1;changed=changed.replace(before,after,1)
exec(compile(changed,__file__+':same_closed_reader_and_completion_boundary','exec'))
