"""Private backward-only KV replicas with original CPU partial-add order.

Loaded only after the guarded operation worker imports the pinned Torch build.
This body is a candidate, not a whole-native arithmetic-equivalence proof.
"""
import hashlib
import inspect
from types import FunctionType, SimpleNamespace

import torch
from torch.autograd.function import once_differentiable


class _ReplicaBackwardBody:
    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        query, key, value = ctx.saved_tensors
        query_device, key_device, value_device = query.device, key.device, value.device
        key_dtype, value_dtype = key.dtype, value.dtype
        grad_query = torch.empty_like(query, device=query_device)
        grad_key = torch.zeros_like(key, dtype=torch.float32, device=key_device)
        grad_value = torch.zeros_like(value, dtype=torch.float32, device=value_device)
        groups = query.shape[1] // key.shape[1]
        if groups not in (2, 8) or query.shape[1] != 32:
            raise ValueError("Prepared local2/global8 query-head geometry only")
        replicas = 1 if groups == 2 else 2
        native_kv_chunk = max(1, 4 // groups)
        kv_chunk = key.shape[1]
        for start in reversed(range(0, query.shape[2], QUERY_CHUNK)):
            end = min(start + QUERY_CHUNK, query.shape[2])
            k_start = 0 if ctx.window is None else max(0, start - ctx.window + 1)
            for head in reversed(range(0, key.shape[1], kv_chunk)):
                head_end = min(head + kv_chunk, key.shape[1])
                q_begin, q_end = head * groups, head_end * groups
                # One KV head may serve more than four query heads. Split its
                # queries while accumulating every contribution to the same KV.
                for q_start in reversed(range(q_begin, q_end, BACKWARD_QUERY_HEAD_CHUNK)):
                    q_stop = min(q_start + BACKWARD_QUERY_HEAD_CHUNK, q_end)
                    with torch.enable_grad():
                        q = query[:, q_start:q_stop, start:end].detach().requires_grad_()
                        k = key[:, head:head_end, k_start:end].detach().float()
                        v = value[:, head:head_end, k_start:end].detach().float()
                        if replicas == 2:
                            k = k.repeat_interleave(replicas, dim=1).detach()
                            v = v.repeat_interleave(replicas, dim=1).detach()
                        k.requires_grad_()
                        v.requires_grad_()
                        output = kernel._attend(q, k, v, start, k_start, ctx.window, ctx.scaling)
                        gradients = torch.autograd.grad(output, (q, k, v),
                            grad_output[:, start:end, q_start:q_stop].transpose(1, 2))
                    grad_query[:, q_start:q_stop, start:end].copy_(gradients[0])
                    partial_key, partial_value = gradients[1], gradients[2]
                    for real_head in reversed(range(head, head_end, native_kv_chunk)):
                        real_end = min(real_head + native_kv_chunk, head_end)
                        for part in reversed(range(replicas)):
                            partial_start = (real_head - head) * replicas + part
                            partial_end = partial_start + real_end - real_head
                            grad_key[:, real_head:real_end, k_start:end].add_(
                                partial_key[:, partial_start:partial_end])
                            grad_value[:, real_head:real_end, k_start:end].add_(
                                partial_value[:, partial_start:partial_end])
                    del q, k, v, output, gradients, partial_key, partial_value
        # save_on_cpu unpacking creates fresh CUDA inputs; the accumulation
        # loop has finished, so release them before allocating returned grads.
        del query, key, value
        # Stage completed accumulators once; original CPU casts/return stay unchanged.
        grad_query, grad_key, grad_value = grad_query.cpu(), grad_key.cpu(), grad_value.cpu()
        gradients = _return_gradients(grad_query, grad_key, grad_value, query_device,
            key_device, value_device, key_dtype, value_dtype)
        return (*gradients, None, None, None, None, None, None, None)


def create(native, heads):
    if heads != 32:
        raise ValueError("Prepared replica32 candidate only")
    prior = SimpleNamespace(**{**vars(native.kernel.prior), "KV_HEAD_CHUNK": 32})
    attend_globals = {**native.kernel._attend.__globals__, "QUERY_HEAD_CHUNK": 32, "prior": prior}
    attend = FunctionType(native.kernel._attend.__code__, attend_globals,
                          native.kernel._attend.__name__, native.kernel._attend.__defaults__)
    kernel = SimpleNamespace(**{**vars(native.kernel), "_attend": attend})
    namespace = {**vars(native), "torch": torch, "kernel": kernel,
                 "BACKWARD_QUERY_HEAD_CHUNK": 32}
    unwrapped = inspect.unwrap(_ReplicaBackwardBody.backward)
    backward = once_differentiable(FunctionType(unwrapped.__code__, namespace,
                                               "backward", unwrapped.__defaults__))
    cls = type("OwnedNativeOrderReplicaBackward", (native._ReleasedInputsBackward,),
               {"backward": staticmethod(backward)})
    namespace.update(_ReleasedInputsBackward=cls, _native_order_replica_body=True,
        _native_order_candidate_source=__file__,
        _native_order_original_backward_source_sha256=hashlib.sha256(
            inspect.getsource(native._ReleasedInputsBackward.backward).encode()).hexdigest())
    namespace["tiled_attention_forward"] = FunctionType(native.tiled_attention_forward.__code__, namespace,
        native.tiled_attention_forward.__name__, native.tiled_attention_forward.__defaults__)
    return SimpleNamespace(**namespace)
