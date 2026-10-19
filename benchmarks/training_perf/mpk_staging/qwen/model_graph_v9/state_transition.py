"""Native trained-MTP4 acceptance bookkeeping only; no sampler or fake inference."""
def verification(accepted_drafts,*,anchor_position,context=32768,query_tokens=5):
    if type(accepted_drafts)is not int or not 0<=accepted_drafts<=4 or query_tokens!=5:raise ValueError('This proof covers full original trained-MTP4 target query only')
    if type(anchor_position)is not int or anchor_position<0 or anchor_position+5>context:raise ValueError('Five queried positions must fit original32K')
    count=accepted_drafts+1
    if anchor_position+count>=context:raise ValueError('Remaining-context cap needs native shortened verification; not covered by full5 proof')
    return dict(target_query_positions=list(range(anchor_position,anchor_position+5)),consumed_positions=list(range(anchor_position,anchor_position+count)),
        accepted_draft_count=accepted_drafts,native_accepted_count=count,recurrent_temporal_column=count-1,
        conv_tail_offset=count-1,conv_tail_width=7-(count-1),BF16_conv_channels=10240,
        correction_or_bonus_emitted_but_unconsumed_position=anchor_position+count,
        rejected_full_KV_positions=list(range(anchor_position+count,anchor_position+5)),
        FP32_state_shape=[48,128,128],BF16_conv_layout='nativeSD/DS declared; never reinterpret',trained_layer_indices=[0,0,0,0],
        missing='No actual verifier/RNG/state-copy/MTP-KV reconciliation, EOS/shortened drafts/cancellation implemented here')
