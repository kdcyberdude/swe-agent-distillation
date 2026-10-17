"""Bit-preserving input packing for an already admitted original native snapshot."""
def control_values(plan):
    slots=plan['compact_state_slots'];count=plan['native_accepted_count'];capacity=plan['compact_slot_count']
    if len(slots)!=5 or not 1<=count<=5 or not 2<=capacity<=6 or any(type(i)is not int or not 1<=i<capacity for i in slots):raise ValueError('Original MTP5 compact state/control contract')
    if plan['compact_source_slot']!=slots[count-1]:raise ValueError('Native accepted-count source column changed')
    return [0,5,count,*slots]

def pack_snapshot(torch,snapshot):
    from qwen_mtp_gdn_schema_v8 import validate_tensor_metadata
    if not snapshot['native_operation_completed'] or not snapshot['validated_tensor_metadata']:raise ValueError('Actual completed original post-conv capture required')
    validate_tensor_metadata(snapshot['metadata'])
    if snapshot['gate_activation']!='silu' or snapshot['scale']!=128**-.5 or snapshot['norm_eps']!=1.e-6:raise ValueError('Original GDN gate/scale/epsilon changed')
    tensors=snapshot['tensors'];plan=snapshot['plan'];controls=control_values(plan)
    if tensors['dt_bias'].dtype not in (torch.bfloat16,torch.float32):raise ValueError('Task129 does not yet cover native FP16 bias, never convert it')
    qkv=tensors['mixed_qkv'].contiguous()
    # Packing copies identical BF16 representations; no arithmetic/quantization.
    abgate=torch.cat((tensors['a'],tensors['b'],tensors['output_gate'].view(5,6144)),dim=1).contiguous()
    before=tensors['before_state'];slots=plan['compact_slot_count']
    state=torch.zeros((slots,48,128,128),dtype=torch.float32,device=before.device)
    state[1:].copy_(before)
    control=torch.tensor(controls,dtype=torch.int32,device=before.device).view(1,8)
    out=torch.empty((5,6144),dtype=torch.bfloat16,device=before.device)
    return (qkv,abgate,tensors['A_log'].view(1,48),tensors['dt_bias'].view(1,48),tensors['norm_weight'].view(1,128),control,state.view(slots,786432),out)

def bind(runtime,buffers):
    if runtime.mode!='onepass' or runtime._is_compiled or runtime.target_cc not in (89,120):raise ValueError('Actual fresh admitted ONEPASS runtime required')
    names=('qkv','abgate','A_log','dt_bias','norm','control','state','output')
    symbols=[runtime.attach_input(t,name='original_GDN_'+n) for n,t in zip(names,buffers,strict=True)]
    runtime.qwen_original_gdn_mtp5_layer(*symbols)
    return symbols[-2:]
