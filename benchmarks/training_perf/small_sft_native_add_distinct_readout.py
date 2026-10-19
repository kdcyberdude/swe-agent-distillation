"""Close the unchanged component gates for matched disjoint operand addresses."""
from pathlib import Path


if __name__=='__main__':
    source = Path(__file__).with_name('small_sft_native_add_cost_readout.py').read_text()
    for before,after in [
        ('small-sft70-native-add-cost-GPU-20261018-v1','small-sft70-native-add-distinct-GPU-20261018-v1'),
        ('native-add-cost-GPU-v1','native-add-distinct-GPU-v1'),
        ('native_add_cost_closed_v1.json','native_add_distinct_closed_v1.json'),
        ("            assert report['passed'] and report['GPU_UUID']==launch['uuids'][device]",
         "            assert report['disjoint_operand_copies']\n"
         "            assert report['passed'] and report['GPU_UUID']==launch['uuids'][device]"),
        ('Output-only and left-compressed input placements have separate controls',
         'Controls and candidate use disjoint operand copies with matching values and strides; output-only and left-compressed input placements have separate controls'),
    ]:
        assert source.count(before)==1
        source = source.replace(before,after,1)
    exec(compile(source,__file__+':readout','exec'))
