"""Close completed two-block GPU evidence with stable final-input hashes."""
import json
from pathlib import Path

from small_sft_ptx_launch import block_shape

from small_sft_receiver_heads_readout import O,Q,read,sha


def rewrite():
    source = Path(__file__).with_name('small_sft_gluon_shared_n32_readout.py').read_text()
    edits = [
        ('small-sft70-gluon-shared-N32-GPU-20261018-v1','small-sft70-gluon-two-blocks-GPU-20261018-v1'),
        ('gluon-shared-N32-GPU-v1','gluon-two-blocks-GPU-v1'),
        ('gluon_shared_n32_GPU_closed_v1.json','gluon_two_blocks_GPU_closed_v1.json'),
        ("'shared_n32'","'two_blocks'"),
        ('import small_sft_gluon_shared_n32 as implementation','import small_sft_gluon_two_blocks as implementation'),
        ('[64,32,8,512,False]','[32,32,4,512,False]'),
        ('gluon-shared-N32-CPU-v2/offline','gluon-two-blocks-finish-CPU-v2/offline'),
        ("        assert candidate['kernel_resources']==dict(registers=254,spills=0,shared_bytes=73728)",
         '        # The outer deferred reader joins per-architecture resources.'),
    ]
    for before,after in edits:
        assert source.count(before)>=1,before
        source = source.replace(before,after)
    return source


if __name__=='__main__':
    label = 'small-sft70-gluon-two-blocks-GPU-20261018-v1'
    receipt = read(Q/label/'receipt.json')
    assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
    run = O/'gluon-two-blocks-GPU-v1'
    deferred_files = [Q/label/name for name in ('job.json','launch.json','receipt.json')]+[run/'result.json']
    deferred_files += [run/f'gpu{device}'/name for device in (0,2) for name in ('result.json','candidate.ptx')]
    deferred_files += [O/'gluon-two-blocks-finish-CPU-v2/offline'/f'sm{arch}'/name for arch in (89,120) for name in ('result.json','forward.cubin')]
    deferred_digests = {str(p):sha(p) for p in deferred_files}
    deferred_folder = O/'gluon-two-blocks-readout-CPU-v1'
    deferred_folder.mkdir(exist_ok=False)
    (deferred_folder/'inputs.json').write_text(json.dumps(dict(
        files=deferred_digests,scope='Final inputs hashed only after the GPU terminal0 receipt; rechecked after readout. No raw captures or model weights duplicated.'),indent=2)+'\n')
    assert read(run/'result.json')['passed']
    for device,arch in ((0,120),(2,89)):
        report = read(run/f'gpu{device}/result.json')
        proof = read(O/'gluon-two-blocks-finish-CPU-v2/offline'/f'sm{arch}/result.json')
        assert report['passed'] and proof['eligible_for_GPU'] and proof['original_MMA_work_preserved']
        assert proof['two_blocks_fit_register_shared_budgets'] and proof['normalized_warp_MMA_per64query64keys']==2048
        actual = report['cases']['two_blocks']['kernel_resources']
        assert actual['registers']==proof['registers']<=255 and actual['shared_bytes']==proof['shared_bytes']
        if proof['stack_bytes']==0:assert actual['spills']==0
        assert report['cases']['two_blocks']['cubin_sha256']==report['offline_cubin_sha256'] or (proof['stack_bytes']==0 and actual['spills']==0)
        assert block_shape((run/f'gpu{device}/candidate.ptx').read_text())==('reqntid',(128,1,1))
    exec(compile(rewrite(),__file__+':readout','exec'))
    assert all(sha(Path(name))==digest for name,digest in deferred_digests.items())
    result_path = O/'gluon_two_blocks_GPU_closed_v1.json'
    result = read(result_path)
    result.update(final_inputs_sha256=sha(deferred_folder/'inputs.json'),
        final_inputs_unchanged=True,scope='Original full32K primal cost/native-difference gates; deferred final-input hashes and archived source/work checks. Conditional two-block resource capacity is not actual occupancy. No FP32, model, quality or MFU qualification.')
    for row in result['rows']:
        row['normalized_warp_MMA_per64query64keys'] = sum(row['actual_MMA_by_product_per32keys'].values())*4*2*2
        assert row['normalized_warp_MMA_per64query64keys']==2048
    result_path.write_text(json.dumps(result,indent=2)+'\n')
