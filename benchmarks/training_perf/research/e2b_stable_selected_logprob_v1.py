"""Unchanged FP32 selected log-softmax forward; stable target-residual VJP."""
import torch


class SelectedLogprob(torch.autograd.Function):
    @staticmethod
    def forward(ctx,logits,targets):
        if logits.dtype!=torch.float32 or targets.dtype!=torch.long:
            raise ValueError('FP32 score logits and integer selected targets required')
        ctx.save_for_backward(logits,targets)
        return torch.log_softmax(logits,-1).gather(1,targets[:,None]).squeeze(1)

    @staticmethod
    def backward(ctx,incoming):
        logits,targets=ctx.saved_tensors
        probabilities=torch.softmax(logits,-1)
        probabilities.scatter_(1,targets[:,None],0)
        tail=probabilities.sum(-1)
        gradient=-incoming.float()[:,None]*probabilities
        gradient.scatter_(1,targets[:,None],(incoming.float()*tail)[:,None])
        return gradient,None


def selected(logits,targets):return SelectedLogprob.apply(logits,targets)
