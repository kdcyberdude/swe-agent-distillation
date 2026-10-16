"""Replay the small frozen PLE context projection instead of retaining its large norm input."""
from contextlib import contextmanager


@contextmanager
def binding(torch,gemma):
    from torch.utils.checkpoint import checkpoint
    original=gemma.Gemma4TextModel.project_per_layer_inputs
    state=dict(calls=0,context_evaluations=0,scope='Same native PLE projection, scale, reshape, RMS and addition; token identity is outside the checkpoint closure.')
    def project(module,inputs_embeds,per_layer_inputs=None):
        assert module.hidden_size_per_layer_input and not any(p.requires_grad for p in module.per_layer_model_projection.parameters())
        assert not any(p.requires_grad for p in module.per_layer_projection_norm.parameters())
        state['calls']+=1
        state['input_requires_grad']=inputs_embeds.requires_grad
        def context(inputs):
            state['context_evaluations']+=1
            return original(module,inputs,None)
        projected=checkpoint(context,inputs_embeds,use_reentrant=False)
        if per_layer_inputs is None:return projected
        return (projected+per_layer_inputs)*module.per_layer_input_scale
    gemma.Gemma4TextModel.project_per_layer_inputs=project
    try:yield state
    finally:gemma.Gemma4TextModel.project_per_layer_inputs=original
