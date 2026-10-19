"""Fixed FP64 and full-byte token-frame proof for single-BF16 attention."""
import argparse
import inspect
from pathlib import Path

try:
    from . import large_sft_partitioned_global_probe as parent
    from . import large_sft_single_bf16_token_frame as candidate
except ImportError:
    import large_sft_partitioned_global_probe as parent
    import large_sft_single_bf16_token_frame as candidate


def full_reference(torch,q,k,v,incoming):
    operation=candidate.single.create(torch,enabled=True)
    result={'Y':operation.forward(q,k,v,None).cpu().contiguous()}
    for name,value in zip(('gQ','gK','gV'),operation.vjp(q,k,v,incoming,None)):
        result[name]=value.cpu().contiguous()
    return result


SEAMS=(
    ("schema='large_sft_partitioned_global_token_frame_v1'","schema='large_sft_single_bf16_token_frame_v1'"),
    ("scope='Same-card current native frame versus KV0 native fallback plus KV1..3 cached persistent-PDS; actual represented training operands. No transport/model update/MFU qualification.'",
     "scope='Single-product token frame versus its separately screened single-product full operation on actual training operands. Full bytes, FP64 groups0/3, zero and natural tail; no model update/MFU/quality qualification.'"),
    ('expected_heads=3 if provider is candidate.provider else 4','expected_heads=4'),
    ("            if provider is candidate.provider:\n"
     "                stats['partition']=dict(layer.partitioned_step.ledger)\n"
     "                assert stats['partition']['calls']==32 and stats['partition']['tokens']==total\n",
     "            # All four KV heads remain on this device.\n"),
    ("native=timed('current_native_frame',lambda:execute(candidate.parent.provider,'native'))",
     "native=timed('single_full_operation',lambda:_full_reference(torch,q,k,v,incoming))"),
    ("native_frame_reference.safetensors","single_full_operation_reference.safetensors"),
    ("report['native_reference']","report['single_full_operation_reference']"),
    ("timed('partitioned_frame',lambda:execute(candidate.provider,'partitioned',native))",
     "timed('single_token_frame',lambda:execute(candidate.provider,'single_token_frame',native))"),
    ("timed('partitioned_zero_incoming',lambda:execute(candidate.provider,'partitioned_zero',native,zero=True))",
     "timed('single_token_zero_incoming',lambda:execute(candidate.provider,'single_token_zero',native,zero=True))"),
    ("assert len(report['checks'])==3*32*4","assert len(report['checks'])==2*32*4"),
    ("scope='Native and candidate have identical full represented bytes; these reference errors apply to both.'",
     "scope='The screened single-product full operation and token frame have identical full represented bytes; these reference errors apply to both.'"),
)


def source():
    original=inspect.getsource(parent.run);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original,'Original full-coordinate/FP64/zero/resource/failure checks retained'
    return changed


_scope={**vars(parent),'candidate':candidate,'_full_reference':full_reference}
exec(compile(source(),__file__+':screen_single_product_token_frame','exec'),_scope)
run=_scope['run']
validate_plan=parent.validate_plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run(validate_plan(parent.json.loads(args.plan.read_text())),args.output)
