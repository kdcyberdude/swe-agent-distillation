"""Guarded native-module sharing for a private31B PP6 MTP compatibility probe."""


def share_native_embedding(draft_model,target):
    model=draft_model.model;embedding=target.model.embed_tokens
    head=draft_model.lm_head;head_weight=head.weight
    if ((model.backbone_hidden_size,model.hidden_size,model.vocab_size)!=(5376,1024,262144) or
            target.model.config.hidden_size!=5376 or target.model.config.num_hidden_layers!=60 or
            tuple(embedding.weight.shape)!=(262144,5376) or tuple(head_weight.shape)!=(262144,1024) or
            str(embedding.weight.dtype)!='torch.bfloat16' or str(head_weight.dtype)!='torch.bfloat16' or
            not embedding.weight.is_contiguous() or embedding.weight.device!=head_weight.device):
        raise ValueError('Require complete same-device native31B/BF16 target embedding and original1024-wide draft head')
    if model.embed_tokens is embedding:raise ValueError('Embedding was already replaced before this private hook')
    del model.embed_tokens
    model.embed_tokens=embedding
    if draft_model.lm_head is not head or draft_model.lm_head.weight is not head_weight:
        raise ValueError('Assistant own draft-dimensional output head changed')
    return dict(shared_native_target_embedding=model.embed_tokens is embedding,
        target_embedding_shape=list(embedding.weight.shape),draft_head_shape=list(head_weight.shape),
        target_dtype=str(embedding.weight.dtype),draft_dtype=str(head_weight.dtype),
        target_device=str(embedding.weight.device),assistant_own_output_head_preserved=True,
        extra_embedding_weight_bytes=0)
