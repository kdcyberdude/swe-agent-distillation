"""Fixed E2B useful-work subdivisions, with output-hook-proven attention identity.

Only original forwards register tensor hooks. The MLP input is the fresh
pre-feedforward norm result; no decoder backward hook wraps shared-KV tensors.
"""
from contextlib import contextmanager
from pathlib import Path
import importlib.util


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


query = load('fine_query600', Path(__file__).resolve().parent /
             'small_sft20_query_binding.py')
require = query.frozen.require
GROUP = 3
GROUPS = (35 + GROUP - 1) // GROUP
RECORDS_PER_UPDATE = 3 * GROUPS + 2


def attention_work(torch, func, args, kwargs, tokens, config, layer_index):
    """Keep actual gradient flags separate from the frozen useful-work ledger.

    HF checkpointing marks frozen embedding outputs differentiable. Its first
    attention K VJP then executes, while attention_split deliberately credits6
    matrix products there and8 elsewhere. Layer identity comes from the actual
    original attention output-gradient hook, never backward call order.
    """
    native = func == torch.ops.aten._scaled_dot_product_efficient_attention_backward.default
    hybrid = func == torch.ops.aten._efficient_attention_backward.default
    flash = func == torch.ops.aten._flash_attention_backward.default
    require(native or hybrid or flash, 'Known efficient/Flash attention backward schema')
    q, k, v = args[1:4]
    require(q.ndim == k.ndim == v.ndim == 4 and q.shape == k.shape == v.shape,
            'Repeated equal-head single-document attention')
    if native:
        batch, heads, length, dim = q.shape
        needs = tuple(bool(flag) for flag in args[10][:3])
        require(needs == tuple(x.requires_grad for x in (q, k, v)) and not args[10][3],
                'Original native q/k/v gradient flags and frozen mask')
    else:
        batch, length, heads, dim = q.shape
        needs = tuple(x.requires_grad for x in (q, k, v))
        if flash:
            require(dim == 256 and args[10] == 0. and args[11] is True
                    and kwargs.get('scale') == 1. and kwargs.get('window_size_left') == 511
                    and kwargs.get('window_size_right') == 0, 'Original causal512 Flash VJP')
        else:
            require(kwargs.get('window_size') == (config.sliding_window if q.shape[-1] == 256 else None) and args[14] == 1
                    and not args[15], 'Original causal512 hybrid VJP')
    require(batch == 1 and length == tokens and heads == config.num_attention_heads
            and dim in (256, 512), 'Fixed E2B local256/global512 geometry')
    require(type(layer_index) is int and 0 <= layer_index < len(config.layer_types)
            and dim == (256 if config.layer_types[layer_index] == 'sliding_attention' else 512),
            'Actual attention operator matches its output-hook layer identity')
    window = min(tokens, config.sliding_window) if dim == 256 else tokens
    pairs = window * (window + 1) // 2 + max(0, tokens - window) * window
    actual_coefficient = 2 * (sum(needs) + int(needs[0] or needs[1]))
    coefficient = 6 if layer_index == 0 else 8
    require(needs[0] and needs[2] and actual_coefficient >= coefficient,
            'Actual q/v VJPs cover the unchanged original useful attention contract')
    return coefficient * heads * dim * pairs, dict(
        family='native' if native else 'flash' if flash else 'hybrid', head_dim=dim,
        layer_index=layer_index, needs_input_grad=list(needs), coefficient=coefficient,
        actual_coefficient=actual_coefficient, pairs=pairs,
        excluded_checkpoint_K_VJP_flops=(actual_coefficient - coefficient) * heads * dim * pairs)


class Observer(query.Observer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tensor_handles = []
        self.summaries = []

    def safe(self, function, *args):
        if self.capture_disabled:
            return None
        try:
            return function(*args)
        except Exception as error:
            self.disable_capture('fine_scope: ' + type(error).__name__ + ': ' + str(error), missing_unit=True)
            return None

    def active_forward(self):
        return self.small_active and self.phase() == 'forward' and not self.capture_disabled

    def install_small(self, torch, policy, phase):
        super().install_small(torch, policy, phase)  # Preserve the original actual Linear ledger.
        self.phase = phase
        policy = policy.module if hasattr(policy, 'module') else policy
        layers = policy.text_model.layers
        require(len(layers) == 35 and all(not p.requires_grad for layer in layers for p in layer.mlp.parameters()),
                'Fixed35-layer frozen E2B MLP')
        require(not policy.text_model.embed_tokens.weight.requires_grad
                and not layers[0].self_attn.k_proj.weight.requires_grad,
                'Original frozen embedding and first K projection weights')
        self.layers = layers
        for index, layer in enumerate(layers):
            def before(module, inputs, index=index):
                if self.active_forward():
                    self.safe(self.forward_begin, index)
            def after(module, inputs, output, index=index):
                if self.active_forward():
                    self.safe(self.forward_end, index)
            def mlp_before(module, inputs, index=index):
                if self.active_forward():
                    self.mlp_start[index] = self.small_linear[1]
            def mlp_after(module, inputs, output, index=index):
                if self.active_forward():
                    self.safe(self.mlp_hooks, index, inputs[0], output)
            def attention_after(module, inputs, output, index=index):
                if self.active_forward():
                    self.safe(self.attention_hook, index, output)
            self.handles.extend((layer.register_forward_pre_hook(before), layer.register_forward_hook(after),
                                 layer.mlp.register_forward_pre_hook(mlp_before), layer.mlp.register_forward_hook(mlp_after),
                                 layer.self_attn.register_forward_hook(attention_after)))

    def attention_hook(self, index, output):
        require(index not in self.attention_forward and isinstance(output, tuple) and output[0].requires_grad,
                'One original differentiable attention output per layer')
        self.attention_forward.add(index)
        def incoming(gradient):
            def capture():
                require(self.phase() == 'backward' and self.attention_ready is None
                        and index not in self.attention_started,
                        'One unambiguous original attention VJP ready for its actual operator')
                self.attention_started.add(index)
                self.attention_ready = index
            self.safe(capture)
            return None
        self.tensor_handles.append(output[0].register_hook(incoming))

    def forward_begin(self, index):
        require(index == len(self.forward_seen), 'Original forward layer order without replay')
        self.forward_seen.append(index)
        if index % GROUP == 0:
            self.forward_ticket = self.begin('small_original_forward_layers_' + str(index), 'forward', None)
            self.forward_linear_start = self.small_linear[0]

    def forward_end(self, index):
        if (index + 1) % GROUP == 0 or index == 34:
            first = index - index % GROUP
            attention = 0
            for layer in range(first, index + 1):
                kind, dim = self.config.layer_types[layer], self.head_dims[layer]
                window = min(self.tokens, self.config.sliding_window) if kind == 'sliding_attention' else self.tokens
                pairs = window * (window + 1) // 2 + max(0, self.tokens - window) * window
                attention += 4 * self.config.num_attention_heads * dim * pairs
            credit = self.small_linear[0] - self.forward_linear_start + attention
            self.forward_credit += credit
            if self.forward_ticket:
                self.forward_ticket['row']['useful_flops'] = credit
            self.end(self.forward_ticket)

    def mlp_hooks(self, index, inputs, output):
        require(index not in self.mlp_work and inputs.requires_grad and output.requires_grad,
                'One original differentiable fresh MLP input/output')
        value = self.small_linear[1] - self.mlp_start[index]
        require(value > 0, 'Actual original frozen MLP input VJP ledger')
        self.mlp_work[index] = value
        state = dict(group=None, begun=False, ended=False)
        def incoming(gradient):
            def capture():
                require(not state['begun'], 'One original MLP incoming gradient')
                state['begun'] = True
                state['group'] = self.group_begin('mlp', value)
            self.safe(capture)
            return None
        def completed(gradient):
            def capture():
                require(state['begun'] and not state['ended'], 'MLP input gradient follows all chunk VJPs')
                state['ended'] = True
                self.mlp_completed.append(index)
                self.group_end(state['group'])
            self.safe(capture)
            return None
        self.tensor_handles.extend((output.register_hook(incoming), inputs.register_hook(completed)))

    def group_begin(self, family, value):
        groups = self.groups[family]
        if not groups or groups[-1]['count'] == GROUP:
            ticket = self.begin('small_original_' + family + '_VJP_group_' + str(len(groups)), 'backward', 0)
            groups.append(dict(ticket=ticket, count=0, completed=0, flops=0,
                               expected=min(GROUP, 35 - len(groups) * GROUP)))
        group = groups[-1]
        group['count'] += 1
        group['flops'] += value
        if group['ticket']:
            group['ticket']['row']['useful_flops'] = group['flops']
        return group

    def group_end(self, group):
        group['completed'] += 1
        if group['completed'] == group['expected']:
            self.end(group['ticket'])

    @contextmanager
    def small_forward(self, tokens, config, head_dims):
        if self.update == 0:
            yield
            return
        self.tokens, self.config, self.head_dims = tokens, config, head_dims
        self.small_linear = [0, 0]
        self.small_active = self.update > 0
        self.forward_seen, self.mlp_completed = [], []
        self.mlp_start, self.mlp_work = {}, {}
        self.forward_credit = 0
        self.groups = dict(mlp=[], attention=[])
        self.attention_calls = []
        self.attention_forward, self.attention_started = set(), set()
        self.attention_ready = None
        ticket = self.begin('small_original_forward_residual', 'forward', None)
        try:
            yield
            def finish():
                af, ab = query.frozen.attention_split(tokens, config, head_dims)
                require(len(self.forward_seen) == len(self.mlp_work) == len(self.attention_forward) == 35,
                        'All original decoder forwards and MLP ledgers captured')
                self.small_work = self.small_linear[1] + ab
                self.attention_expected = ab
                residual = self.small_linear[0] + af - self.forward_credit
                require(residual >= 0, 'Nonoverlapping original forward useful ledger')
                if ticket:
                    ticket['row']['useful_flops'] = residual
            self.safe(finish)
        finally:
            self.small_active = False
            self.end(ticket)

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
                                observer.torch.ops.aten._flash_attention_backward.default):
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

    def finish_backward(self, ticket):
        require(len(self.attention_calls) == len(self.mlp_completed) == 35
                and sorted(self.mlp_completed) == list(range(35))
                and sorted(row['layer_index'] for row in self.attention_calls) == list(range(35))
                and len(self.attention_started) == 35 and self.attention_ready is None,
                'All35 identified original attention and frozen MLP VJPs')
        attention = sum(row['useful_flops'] for row in self.attention_calls)
        require(attention == self.attention_expected, 'Exact original attention_split backward conservation')
        require(all(len(groups) == GROUPS and all(group['count'] == group['completed'] == group['expected'] for group in groups)
                    for groups in self.groups.values()), 'Eighteen completed real groups per VJP family including the single-layer tail')
        mlp = sum(self.mlp_work.values())
        residual = self.small_work - attention - mlp
        require(residual >= 0, 'Disjoint original backward useful-work ledger')
        if ticket:
            ticket['row']['useful_flops'] = residual
        self.summaries.append(dict(update=self.update, original_linear_flops=list(self.small_linear),
            original_backward_flops=self.small_work, attention_backward_flops=attention,
            mlp_input_VJP_flops=mlp, backward_residual_flops=residual,
            forward_group_flops=self.forward_credit, records_expected=RECORDS_PER_UPDATE,
            excluded_checkpoint_K_VJP_flops=sum(row['excluded_checkpoint_K_VJP_flops'] for row in self.attention_calls),
            attention_calls=self.attention_calls))

    def close(self, *, failed=False):
        for handle in self.tensor_handles:
            handle.remove()
        self.tensor_handles.clear()
        super().close(failed=failed)

    def receipt(self):
        value = super().receipt()
        value.update(fine_grained_small_shared_KV_VJP_timing='actual_attention_op_and_fresh_MLP_input_enclosures',
            fine_observer=True, grouped_scope_size=GROUP, per_update_useful_conservation=self.summaries,
            fine_observer_version=3, attention_identity='Original self_attn output-gradient hook matched to actual backward operator',
            accounting_contract='Original Linear flags plus exact attention_split; replay credit zero; residual subtraction',
            additional_tensor_arithmetic=0, additional_tensor_copies=0)
        return value
