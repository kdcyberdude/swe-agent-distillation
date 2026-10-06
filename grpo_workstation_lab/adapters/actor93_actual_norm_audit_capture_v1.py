"""Capture-only actual factory19 norm endpoints; never replace policy outputs."""
from functools import partial

import torch

from qat_bf16_recomputed_policy_v5 import RecomputedRMSNorm
from qat_recomputed_qv_norm_policy_v1 import RecomputedQNorm


def native_reference(inputs, weight, configuration, stem):
    if inputs.shape[-1] != 5376:
        from actor93_qkv_norm_endpoint_reference_v1 import native_reference as qkv_reference
        return qkv_reference(inputs, weight, stem)
    from actor93_norm_audit_literal5376_kernel_v1 import triton_red_fused_rms_norm_0
    x = inputs.reshape(-1, 5376).contiguous(); output = torch.empty_like(x)
    triton_red_fused_rms_norm_0[(x.shape[0],)](x, weight.contiguous(), output, x.shape[0], 5376,
        XBLOCK=1, R0_BLOCK=configuration['R0_BLOCK'], num_warps=configuration['num_warps'],
        num_stages=1, enable_fp_fusion=False)
    return output.reshape_as(inputs)


class ActualNormAudit:
    def __init__(self, reference=native_reference):
        self.reference = reference
        self.active_case = None
        self.records, self.saved, self.handles = [], [], []
        self.saved_bytes = 0
        self.available_widths = {5376, 256, 512}

    def begin(self, case):
        if self.active_case is not None: raise RuntimeError('Previous norm audit case still active')
        self.active_case = {'segment_index': case['segment_index'], 'input_tokens': len(case['prompt']),
            'sequence_tokens': len(case['prompt']) + len(case['generated'])}

    def capture(self, stem, module, arguments, output):
        if self.active_case is None: raise RuntimeError('Exact genuine case context missing for norm audit')
        inputs = arguments[0]
        if inputs.dtype != torch.bfloat16 or output.dtype != torch.bfloat16 or inputs.shape != output.shape:
            raise RuntimeError('Exact BF16 same-shape norm endpoints required')
        width = inputs.shape[-1]
        record = {**self.active_case, 'stem': stem, 'shape': list(inputs.shape),
            'weighted': bool(module.with_scale), 'width': width, 'endpoint_values_changed': False,
            'reference_scope': 'Literal actor93 norm on actual learner pre-norm inputs; actor activations/carry/cache not captured',
            'comparisons': []}
        if width not in self.available_widths:
            record['reference_available'] = False
            record['unavailable_reason'] = 'No actual93 literal reference for this width; no substitute arithmetic used'
            position = self.active_case['input_tokens'] + {0: 44, 13: 7}[self.active_case['segment_index']] - 1
            position = min(position, inputs.shape[1] - 1)
            saved = {'segment_index': self.active_case['segment_index'], 'stem': stem,
                'reference_unavailable': True, 'token_position': position, 'head_index': 0,
                'input': inputs[0, position].reshape(-1, width)[0].detach().to('cpu', copy=True),
                'learner_output': output[0, position].reshape(-1, width)[0].detach().to('cpu', copy=True)}
            if module.with_scale: saved['weight'] = module.weight.detach().to('cpu', copy=True)
            self.saved_bytes += sum(value.numel() * value.element_size() for value in saved.values() if isinstance(value, torch.Tensor))
            if self.saved_bytes > 64 * 1024**2: raise RuntimeError('Compact actual norm capture exceeds64MiB')
            self.saved.append(saved)
        else:
            record['reference_available'] = True
            configurations = ({'R0_BLOCK': 1024, 'num_warps': 8, 'scope': 'actual93_decoder_kernel0_2_reduction'},
                {'R0_BLOCK': 8192, 'num_warps': 16, 'scope': 'actual93_standalone5376_bound_variant'}) if width == 5376 else (
                {'XBLOCK': 2, 'R0_BLOCK': width, 'num_warps': 4 if width == 256 else 8,
                    'scope': 'actual93_QKV_literal_endpoint_reduction',
                    'pointwise_standalone_XBLOCK': 256, 'historical_pointwise_launch_proved': False},)
            selected = 0
            for configuration in configurations:
                totals = {'elements': 0, 'changed_values': 0, 'max_abs': 0., 'abs_sum': 0., 'nonexact_rows': 0}
                for start in range(0, inputs.shape[1], 1024):
                    x, y = inputs[:, start:start + 1024], output[:, start:start + 1024]
                    weight = module.weight.detach() if module.with_scale else None
                    expected = self.reference(x.detach(), weight, configuration, stem)
                    delta = (y.float() - expected.float()).abs()
                    if not bool(torch.isfinite(delta).all()): raise RuntimeError('Nonfinite actual norm reference comparison')
                    changed = delta.ne(0); per_row = changed.reshape(-1, width).any(-1)
                    totals['elements'] += delta.numel(); totals['changed_values'] += int(changed.sum())
                    totals['max_abs'] = max(totals['max_abs'], float(delta.max()))
                    totals['abs_sum'] += float(delta.sum()); totals['nonexact_rows'] += int(per_row.sum())
                    if bool(per_row.any()) and selected < 2:
                        index = int(per_row.nonzero()[0]); flat_x = x.reshape(-1, width); flat_y = y.reshape(-1, width)
                        flat_expected = expected.reshape(-1, width)
                        saved = {'segment_index': self.active_case['segment_index'], 'stem': stem,
                            'configuration': dict(configuration), 'token_chunk_start': start, 'flattened_chunk_row': index,
                            'input': flat_x[index].detach().to('cpu', copy=True),
                            'learner_output': flat_y[index].detach().to('cpu', copy=True),
                            'native_output': flat_expected[index].detach().to('cpu', copy=True)}
                        if weight is not None: saved['weight'] = weight.to('cpu', copy=True)
                        size = sum(v.numel() * v.element_size() for v in saved.values() if isinstance(v, torch.Tensor))
                        if self.saved_bytes + size > 64 * 1024**2: raise RuntimeError('Compact actual norm capture exceeds64MiB')
                        self.saved_bytes += size; self.saved.append(saved); selected += 1
                    del expected, delta, changed, per_row
                record['comparisons'].append({'configuration': dict(configuration), **totals,
                    'exact_equal': totals['changed_values'] == 0, 'mean_abs': totals['abs_sum'] / totals['elements']})
        self.records.append(record)
        return None  # A forward hook returning None preserves the original object/output.

    def finish(self):
        case = self.active_case
        if case is None: raise RuntimeError('No active actual norm case')
        records = [row for row in self.records if row['segment_index'] == case['segment_index']]
        if len(records) != 421 or len({row['stem'] for row in records}) != 421:
            raise RuntimeError('Each of421 actual norm calls required exactly once')
        self.active_case = None
        return {'case': case, 'norm_calls': len(records), 'reference_available_norms': sum(row['reference_available'] for row in records),
            'reference_unavailable_norms': sum(not row['reference_available'] for row in records),
            'nonexact_norms': sum(any(not c['exact_equal'] for c in row['comparisons']) for row in records),
            'records': records, 'saved_capture_bytes': self.saved_bytes, 'policy_outputs_replaced': False}

    def install(self, policy):
        if not all(p.is_meta for p in policy.parameters()): raise RuntimeError('Capture hooks install before FSDP only')
        keys = tuple(policy.state_dict()); parameters = {n: id(p) for n, p in policy.named_parameters()}
        modules = {n: id(m) for n, m in policy.named_modules()}
        selected = [(name, module) for name, module in policy.text_model.named_modules()
            if type(module) in (RecomputedRMSNorm, RecomputedQNorm)]
        if len(selected) != 421: raise RuntimeError('Exact361weighted/60V norm topology required')
        for name, module in selected: self.handles.append(module.register_forward_hook(partial(self.capture, name)))
        if tuple(policy.state_dict()) != keys or parameters != {n: id(p) for n, p in policy.named_parameters()} \
                or modules != {n: id(m) for n, m in policy.named_modules()}:
            raise RuntimeError('Capture hooks changed state/module/parameter identities')
        return policy
