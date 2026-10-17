"""CPU-only incoming-state and current-verifier contracts; no sampler substitute."""
def incoming(*,slots,accepted_count,anchor,layout,context=32768):
 if len(slots)!=5 or any(type(s)is not int or s<=0 for s in slots) or type(accepted_count)is not int or not 1<=accepted_count<=5:raise ValueError('Actual native five-slot incoming metadata required')
 if layout not in ('SD','DS'):raise ValueError('Actual declared convolution layout required')
 if type(anchor)is not int or not 0<=anchor<context:raise ValueError('Actual 32K anchor required')
 if anchor+5>=context:return {'supported_full_M5':False,'required':'native shortened-query/EOS/context-cap path; do not pad to five','anchor':anchor,'context':context}
 return {'supported_full_M5':True,'query_positions':list(range(anchor,anchor+5)),'incoming_accepted_count':accepted_count,'incoming_recurrent_source_slot':slots[accepted_count-1],'incoming_recurrent_source_column':accepted_count-1,'conv_source_block':slots[0],'conv_input_history_offset':accepted_count-1,'conv_history_width':7,'conv_kernel_width':4,'BF16_conv_layout':layout,'current_verifier_acceptance_known':False,'FP32_temporal_rows_preserved':list(slots),'duplicates_native_valid':True}

def after_verification(*,anchor,accepted_drafts,slots,layout,context=32768):
 if type(accepted_drafts)is not int or not 0<=accepted_drafts<=4:raise ValueError('Actual verifier result required, not guessed acceptance')
 incoming_contract=incoming(slots=slots,accepted_count=1,anchor=anchor,layout=layout,context=context)
 if not incoming_contract['supported_full_M5']:return incoming_contract
 count=accepted_drafts+1
 return {'verified_output_count':count,'source_for_NEXT_query':slots[count-1],'source_column_for_NEXT_query':count-1,'conv_history_offset_for_NEXT_query':count-1,'SD_contiguous_tail_width':7-(count-1),'DS_requires_native_fused_offset_copy':layout=='DS' and count>1,'consumed_target_positions':list(range(anchor,anchor+count)),'discarded_speculative_full_KV_positions':list(range(anchor+count,anchor+5)),'emitted_correction_or_bonus_unconsumed_position':anchor+count,'NEXT_anchor':anchor+count,'trained_layers_for_four_drafts':[0,0,0,0],'missing_execution':'Native rejection sampler/RNG, cache/state movement, draftKV reconciliation, EOS/cancellation/context shortening are not implemented by this metadata contract'}
