"""Exact frozen input-embedding storage for the six admitted training documents.

GPU2 only needs their represented rows; GPU5 retains the full tied LM head.
Keep the embedding module's original forward/scale and reject unknown row IDs
through the native embedding index check. Actual GPU memory/performance still
needs a bounded model run; this helper makes no such qualification claim.
"""
import hashlib
import json
import weakref


def tokens(examples):
    assert len(examples)==6
    rows=sorted({token for example in examples for token in example['input_ids']})
    assert rows and all(type(token) is int and 0<=token<262144 for token in rows)
    return rows


def install(torch,embedding,head,rows):
    """Call before warm-up; test every original input packet before release."""
    original=embedding.weight
    assert original is head.weight and not original.requires_grad and original.dtype==torch.bfloat16
    vocab,width=original.shape
    assert rows==sorted(set(rows)) and rows and 0<=rows[0]<=rows[-1]<vocab
    device=original.device
    before=torch.cuda.memory_stats(device)['requested_bytes.all.current'] if device.type=='cuda' else None
    ids=torch.tensor(rows,device=device,dtype=torch.int64)
    with torch.no_grad():selected=original.index_select(0,ids)
    replacement=torch.nn.Parameter(selected,requires_grad=False)
    del selected
    mapping=torch.full((vocab,),-1,device=device,dtype=torch.int64)
    mapping[ids]=torch.arange(len(rows),device=device,dtype=torch.int64)
    native=embedding.forward
    # Check all selected rows through the actual scaled embedding operation.
    # The old table stays alive only during this pre-warm-up proof.
    checked=0
    with torch.no_grad():
        for start in range(0,len(rows),1024):
            represented=ids[start:start+1024][None,:]
            expected=native(represented).cpu()
            embedding.weight=replacement
            actual=native(mapping[represented]).cpu()
            embedding.weight=original
            assert torch.equal(actual.contiguous().view(torch.int16),expected.contiguous().view(torch.int16))
            checked+=actual.numel()
            del expected,actual,represented
    assert checked==len(rows)*width
    embedding.weight=head.weight=replacement
    embedding.register_buffer('_training_embedding_rows',mapping,persistent=False)
    def forward(input_ids):
        mapped=torch.index_select(embedding._training_embedding_rows,0,input_ids.reshape(-1)).reshape(input_ids.shape)
        return native(mapped)
    embedding.forward=forward
    previous=weakref.ref(original);old_bytes=original.numel()*original.element_size()
    del original,ids
    assert previous() is None,'Original frozen embedding has another owner'
    new_bytes=replacement.numel()*replacement.element_size()+mapping.numel()*mapping.element_size()
    released=None
    if before is not None:
        torch.cuda.synchronize(device)
        released=before-torch.cuda.memory_stats(device)['requested_bytes.all.current']
    return dict(original_vocab=vocab,hidden=width,selected_rows=len(rows),
        row_ID_sha256=hashlib.sha256(json.dumps(rows,separators=(',',':')).encode()).hexdigest(),
        original_weight_bytes=old_bytes,retained_weight_and_map_bytes=new_bytes,
        freed_logical_bytes=old_bytes-new_bytes,selected_scaled_embedding_words_exact=checked,
        measured_requested_byte_decrease_after_CUDA_join=released,
        original_parameter_object_released=True,full_head_retained_on_last_stage_required=True,
        unknown_ID_maps_to_native_invalid_index=True,training_objective_or_arithmetic_changed=False,
        actual_model_memory_qualified=False,MFU_qualified=False)
