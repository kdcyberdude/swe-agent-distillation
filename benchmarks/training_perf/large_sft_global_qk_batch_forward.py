"""Batch only SM89 large global QK, retaining each native softmax/PV call."""
from types import FunctionType,ModuleType

try:
    from . import large_sft_native_softmax_attention as base
except ImportError:
    import large_sft_native_softmax_attention as base

parent,fused,current,ARTIFACTS = base.parent,base.fused,base.current,base.ARTIFACTS
LENGTHS = base.LENGTHS
BEFORE = '        logits = mm(groupq,groupk.transpose(0,1),phase).reshape(groups,length,nkeys)\n'
AFTER = '''        if batch_qk_enabled and window is None and phase == "forward" and nkeys >= 12288:
            if head == 0:
                assert batched_qk[0] is None
                left = q[0,:,start:end].reshape(4,groups*length,dim)
                scores = torch.bmm(left,k[0,:,:end].transpose(1,2),out_dtype=torch.float32)
                batched_qk[0] = (q,k,start,end,scores)
                ledger["forward_mm"] += 1
                ledger["FP32_output_mm"] += 1
                ledger["BF16_input_mm"] += 1
                ledger["batched_global_QK_calls"] = ledger.get("batched_global_QK_calls",0)+1
            ownerq,ownerk,first,last,scores = batched_qk[0]
            assert ownerq is q and ownerk is k and (first,last) == (start,end)
            logits = scores[head//groups].reshape(groups,length,nkeys)
            if head == 32-groups:batched_qk[0] = None
        else:logits = mm(groupq,groupk.transpose(0,1),phase).reshape(groups,length,nkeys)
'''
INITIALIZE = '''    batched_qk = [None]
    batch_qk_enabled = torch.cuda.get_device_capability() == (8,9)
'''


def transform(original):
    source = base.transform(original)
    seam = '    def probability(q,k,start,end,kstart,head,phase,groups,dim,window):\n'
    assert source.count(seam) == source.count(BEFORE) == 1
    changed = source.replace(seam,INITIALIZE+seam).replace(BEFORE,AFTER)
    assert changed.replace(AFTER,BEFORE).replace(INITIALIZE+seam,seam) == source
    return changed


create = FunctionType(base.create.__code__,{**vars(base),'transform':transform},'create')
