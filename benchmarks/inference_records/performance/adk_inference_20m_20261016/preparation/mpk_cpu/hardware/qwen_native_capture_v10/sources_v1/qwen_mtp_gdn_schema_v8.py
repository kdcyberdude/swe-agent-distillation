"""CPU-only exact native post-convolution MTP5 snapshot schema."""


def select_request(starts,state_indices,accepted,*,actual_tokens,num_spec_decodes):
    if len(starts)!=num_spec_decodes+1 or len(state_indices)<num_spec_decodes or len(accepted)<num_spec_decodes:
        raise ValueError('Native speculative request metadata is incomplete')
    if starts[0]!=0 or starts[-1]>actual_tokens or any(b<a for a,b in zip(starts,starts[1:])):
        raise ValueError('Invalid actual speculative token offsets')
    for request in range(num_spec_decodes):
        first,last=starts[request:request+2];slots=state_indices[request]
        if last-first!=5 or len(slots)!=5 or not 1<=accepted[request]<=5 or any(type(s) is not int or s<=0 for s in slots):
            continue
        unique=list(dict.fromkeys(slots));remap={slot:i+1 for i,slot in enumerate(unique)}
        return dict(request=request,first=first,last=last,query_tokens=5,native_accepted_count=accepted[request],
            original_state_slots=slots,selected_unique_state_slots=unique,
            original_source_slot=slots[accepted[request]-1],
            compact_state_slots=[remap[s] for s in slots],compact_source_slot=remap[slots[accepted[request]-1]],
            compact_slot_count=1+len(unique),reserved_null_slot=0)
    return None


def validate_tensor_metadata(metadata):
    required=dict(mixed_qkv=((5,10240),'torch.bfloat16'),a=((5,48),'torch.bfloat16'),b=((5,48),'torch.bfloat16'),
        output_gate=((5,48,128),'torch.bfloat16'),native_output=((5,48,128),'torch.bfloat16'),
        A_log=((48,),'torch.float32'))
    for name,(shape,dtype) in required.items():
        row=metadata[name]
        if tuple(row['shape'])!=shape or row['dtype']!=dtype:raise ValueError('Changed original native post-conv tensor: '+name)
    for name in ('before_state','after_state'):
        row=metadata[name]
        if len(row['shape'])!=4 or tuple(row['shape'][1:])!=(48,128,128) or row['dtype']!='torch.float32':
            raise ValueError('Preserve actual original FP32 recurrent states')
    if metadata['before_state']['shape']!=metadata['after_state']['shape']:
        raise ValueError('Native before/after state selection changed')
    if tuple(metadata['dt_bias']['shape'])!=(48,) or metadata['dt_bias']['dtype'] not in ('torch.float32','torch.bfloat16','torch.float16'):
        raise ValueError('Preserve original native dt_bias dtype without conversion')
    if tuple(metadata['norm_weight']['shape'])!=(128,) or metadata['norm_weight']['dtype'] not in ('torch.bfloat16','torch.float32'):
        raise ValueError('Preserve original native norm weight dtype')
    return True
