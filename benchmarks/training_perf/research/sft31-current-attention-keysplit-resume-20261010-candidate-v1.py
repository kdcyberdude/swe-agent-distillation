"""Private stock-ATen split-key backward; no module mutation or extension."""
import inspect
from types import FunctionType, SimpleNamespace


def create(resident, splits, torch):
    if splits not in (2, 4, 8):
        raise ValueError("Prepared stock split2/4/8 only")
    stats = dict(requested_key_splits=splits, common_forward_calls=0,
                 backward_calls=0, deterministic_flags_restored=0,
                 secondary_errors=[], stock_reduction_order_qualified=False)

    class SplitBackward(torch.autograd.Function):
        @staticmethod
        def forward(ctx, query, key, value, allowed, scale):
            if (query.dtype != torch.float32 or key.dtype != query.dtype or value.dtype != query.dtype
                    or allowed.dtype != torch.bool or query.shape[0] != 1
                    or query.shape[1] != 32 or query.shape[-1] != 512):
                raise ValueError("Prepared dense FP32/global512/32-head boolean-mask cohort only")
            # Exact dense preprocessing from the pinned attention.cpp.
            bias = torch.where(allowed, 0.0, torch.scalar_tensor(float('-inf'),
                              dtype=query.dtype, device=allowed.device))
            if any(stride % 8 for stride in bias.stride()[:-1]) or bias.stride(-1) != 1:
                width = bias.shape[-1]
                bias = torch.nn.functional.pad(bias, (0, 8 - width % 8))[..., :width]
            bias = bias.expand(query.shape[0], query.shape[1], query.shape[2], key.shape[2])
            output, lse, seed, offset = torch.ops.aten._scaled_dot_product_efficient_attention.default(
                query, key, value, bias, True, 0.0, False, scale=scale)
            ctx.save_for_backward(query, key, value, bias, output, lse, seed, offset)
            ctx.scale = scale
            stats['common_forward_calls'] += 1
            return output

        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            query, key, value, bias, output, lse, seed, offset = ctx.saved_tensors
            previous = (torch.are_deterministic_algorithms_enabled(),
                        torch.is_deterministic_algorithms_warn_only_enabled())
            if previous != (True, False):
                raise ValueError("Only inside retained strict nested-gradient region")
            primary = None
            try:
                torch.use_deterministic_algorithms(False, warn_only=False)
                gradients = torch.ops.aten._efficient_attention_backward.default(
                    incoming.transpose(1, 2), query.transpose(1, 2), key.transpose(1, 2),
                    value.transpose(1, 2), bias, output.transpose(1, 2), None, None,
                    query.shape[2], key.shape[2], lse, 0.0, seed, offset, 0, False,
                    scale=ctx.scale, num_splits_key=splits, window_size=None,
                    shared_storage_dqdkdv=False)
                stats['backward_calls'] += 1
                return *(gradient.transpose(1, 2) for gradient in gradients[:3]), None, None
            except BaseException as error:
                primary = error
                raise
            finally:
                try:
                    torch.use_deterministic_algorithms(previous[0], warn_only=previous[1])
                    if (torch.are_deterministic_algorithms_enabled(),
                            torch.is_deterministic_algorithms_warn_only_enabled()) != previous:
                        raise RuntimeError("Split-key deterministic flag restoration failed")
                    stats['deterministic_flags_restored'] += 1
                except BaseException as error:
                    stats['secondary_errors'].append(dict(type=type(error).__name__))
                    if primary is None:
                        raise

    def split_sdpa(query, key, value, *, attn_mask, dropout_p, scale, is_causal):
        if dropout_p != 0.0 or is_causal is not False:
            raise ValueError("Original explicit mask/dropout0/causalFalse only")
        return SplitBackward.apply(query, key, value, attn_mask, scale)

    class FunctionalProxy:
        scaled_dot_product_attention = staticmethod(split_sdpa)
        def __getattr__(self, name): return getattr(torch.nn.functional, name)

    class TorchProxy:
        nn = SimpleNamespace(functional=FunctionalProxy())
        def __getattr__(self, name): return getattr(torch, name)

    old_kernel = resident.kernel
    attend = FunctionType(old_kernel._attend.__code__,
                          {**old_kernel._attend.__globals__, 'torch': TorchProxy()},
                          old_kernel._attend.__name__, old_kernel._attend.__defaults__)
    kernel = SimpleNamespace(**{**vars(old_kernel), '_attend': attend})
    namespace = {**vars(resident), 'kernel': kernel}
    old_backward = inspect.unwrap(resident._ReleasedInputsBackward.backward)
    backward = torch.autograd.function.once_differentiable(FunctionType(
        old_backward.__code__, namespace, old_backward.__name__, old_backward.__defaults__))
    cls = type('OwnedStockSplitKeyBackward', (resident._ReleasedInputsBackward,),
               {'backward': staticmethod(backward)})
    namespace.update(_ReleasedInputsBackward=cls, _keysplit_stats=stats,
                     _keysplit_source=__file__, _keysplit_requested=splits)
    namespace['tiled_attention_forward'] = FunctionType(
        resident.tiled_attention_forward.__code__, namespace,
        resident.tiled_attention_forward.__name__, resident.tiled_attention_forward.__defaults__)
    return SimpleNamespace(**namespace)
