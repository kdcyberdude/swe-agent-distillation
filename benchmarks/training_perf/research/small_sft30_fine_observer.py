"""Observe the BMM VJP as one actual operation under the unchanged work ledger."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('small_sft30_base_observer', HERE / 'small_sft20_fine_observer_v2.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
require = base.require


def attention_work(torch, func, args, kwargs, tokens, config, layer_index):
    if func._schema.name != 'small_sft::global_bmm_backward':
        return base.attention_work(torch, func, args, kwargs, tokens, config, layer_index)
    q, k, v = args[1:4]
    require(q.shape == k.shape == v.shape and tuple(q.shape) == (1, tokens, 8, 512),
            'Actual repeated global D512 BMM VJP operands')
    require(type(layer_index) is int and 0 <= layer_index < len(config.layer_types)
            and config.layer_types[layer_index] == 'full_attention', 'Actual output-hook global layer identity')
    needs = tuple(x.requires_grad for x in (q, k, v))
    actual_coefficient = 2 * (sum(needs) + int(needs[0] or needs[1]))
    require(needs[0] and needs[2] and actual_coefficient >= 8,
            'Global BMM VJP covers the original q/k/v gradient contract')
    pairs = tokens * (tokens + 1) // 2
    return 8 * 8 * 512 * pairs, dict(family='native_primal_bmm', head_dim=512,
        layer_index=layer_index, needs_input_grad=list(needs), coefficient=8,
        actual_coefficient=actual_coefficient, pairs=pairs,
        excluded_checkpoint_K_VJP_flops=(actual_coefficient - 8) * 8 * 512 * pairs)


class Observer(base.Observer):
    @contextmanager
    def small_backward(self):
        if self.update == 0:
            yield
            return
        observer = self
        from torch.utils._python_dispatch import TorchDispatchMode
        class AttentionMode(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                if func not in (observer.torch.ops.aten._efficient_attention_backward.default,
                                observer.torch.ops.aten._scaled_dot_product_efficient_attention_backward.default,
                                observer.torch.ops.aten._flash_attention_backward.default,
                                observer.torch.ops.small_sft.global_bmm_backward.default):
                    return func(*args, **kwargs)
                def capture():
                    index = observer.attention_ready
                    require(index is not None, 'Attention backward requires an actual output-hook identity')
                    value, metadata = attention_work(observer.torch, func, args, kwargs, observer.tokens, observer.config, index)
                    observer.attention_calls.append(dict(useful_flops=value, **metadata))
                    return observer.group_begin('attention', value)
                group = observer.safe(capture)
                result = func(*args, **kwargs)
                if group is not None:
                    observer.attention_ready = None
                    observer.safe(observer.group_end, group)
                return result
        ticket = self.begin('small_original_backward_residual', 'backward', None)
        try:
            with AttentionMode():
                yield
            self.safe(self.finish_backward, ticket)
        finally:
            self.end(ticket)
            for handle in self.tensor_handles:
                handle.remove()
            self.tensor_handles.clear()
