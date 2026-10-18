"""Admit the fixed disjoint-operand bracket after its queued CPU gate passes."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_native_add_pool_admit.py').read_text()
    for before,after in [
        ('small-sft70-native-add-pool-CLI-20261018-v1','small-sft70-native-add-distinct-CPU-20261018-v1'),
        ('native-add-pool-CLI-v1/result.json','native-add-distinct-CPU-v1/result.json'),
        ("    assert len(templates)==2 and [job['gpus'] for job in templates]==[[0],[2]]",
         "    assert len(templates)==1 and templates[0]['gpus']==list(range(6)) and templates[0]['kind']=='performance'"),
    ]:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':admission','exec'))
