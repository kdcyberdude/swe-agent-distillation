"""Bounded selected-row hooks on the unchanged literal learner, forward only."""
import json
from pathlib import Path

import torch

MAX_BYTES = 32 * 1024**2


class LearnerRows:
    def __init__(self, query_position=12115):
        self.query_position = query_position
        self.rows = {}
        self.records = []
        self.handles = []
        self.bytes = 0
        self.offsets = {}

    def save(self, label, value, side):
        if isinstance(value, tuple):
            value = value[0]
        if not isinstance(value, torch.Tensor) or value.ndim != 3:
            raise RuntimeError('Full-sequence batch-one learner tensor required')
        if value.shape[0] != 1:
            raise RuntimeError('Batch-one learner endpoint required')
        key = label + '.' + side
        offset = self.offsets.get(key, 0)
        self.offsets[key] = offset + value.shape[1]
        local_position = self.query_position - offset
        if not 0 <= local_position < value.shape[1]:
            return
        row = value[:, local_position:local_position + 1].detach().cpu().contiguous()
        size = row.numel() * row.element_size()
        if self.bytes + size > MAX_BYTES:
            raise RuntimeError('Bounded learner selected rows exhausted')
        if key in self.rows:
            raise RuntimeError('Expected exactly one full-sequence learner endpoint: ' + key)
        self.rows[key] = row.reshape(1, -1)
        self.records.append({'label': label, 'side': side, 'shape': list(value.shape),
            'dtype': str(value.dtype), 'physical_M': value.numel() // value.shape[-1],
            'token_chunk_offset': offset, 'selected_local_row': local_position,
            'query_position': self.query_position, 'tensor_key': key,
            'policy_outputs_replaced': False})
        self.bytes += size

    def install(self, policy):
        # Module hooks observe the existing full-sequence wrappers. The actual
        # native per-chunk M is captured independently below and never inferred
        # from this wrapper M.
        for index, layer in enumerate(policy.text_model.layers):
            selected = {'input_layernorm': layer.input_layernorm,
                'q_proj': layer.self_attn.q_proj, 'k_proj': layer.self_attn.k_proj,
                'v_proj': layer.self_attn.v_proj, 'o_proj': layer.self_attn.o_proj,
                'pre_feedforward_layernorm': layer.pre_feedforward_layernorm,
                'gate_proj': layer.mlp.gate_proj, 'up_proj': layer.mlp.up_proj,
                'down_proj': layer.mlp.down_proj, 'decoder': layer}
            for name, module in selected.items():
                label = f'layer_{index:02d}.{name}'
                def before(_module, arguments, label=label):
                    if arguments:
                        self.save(label, arguments[0], 'input')
                    return None
                def after(_module, _arguments, output, label=label):
                    self.save(label, output, 'output')
                    return None
                if name != 'decoder':
                    self.handles.append(module.register_forward_pre_hook(before))
                self.handles.append(module.register_forward_hook(after))
        self.handles.append(policy.text_model.norm.register_forward_hook(
            lambda _module, _arguments, output: self.save('final_norm', output, 'output')))
        return self

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def publish(self, output, rank, metadata):
        output = Path(output)
        tensor_path = output / f'rank_{rank}_learner_selected_rows.pt'
        with tensor_path.open('xb') as stream:
            torch.save({'rows': self.rows}, stream)
        import compiled93_first_divergence_observer_v1 as actor
        with (output / f'rank_{rank}_learner_selected_rows.json').open('x') as stream:
            json.dump({**metadata, 'kind': 'literal_learner_first_divergence_selected_rows_v1',
                'records': self.records, 'row_bytes': self.bytes,
                'tensor_artifact': str(tensor_path), 'tensor_sha256': actor.ownership.sha(tensor_path),
                'scope': 'Wrapper endpoint M is recorded separately from actual native chunk M. No operator output or policy math replaced.'}, stream, indent=2, sort_keys=True)


def native_chunk_M_recorder(native, receive):
    """Record every existing native call's real M without changing its tensors."""
    original = native._native_forward
    def observed(inputs, spec):
        value = original(inputs, spec)
        receive({'stem': spec['stem'], 'group_stems': list(spec['group_stems']),
            'input_shape': list(inputs.shape), 'output_shape': list(value.shape),
            'input_dtype': str(inputs.dtype), 'output_dtype': str(value.dtype),
            'physical_M': inputs.numel() // inputs.shape[-1],
            'group_shape': list(spec['group_shape']), 'output_slice': list(spec['output_slice']),
            'policy_outputs_replaced': False})
        return value
    native._native_forward = observed
    def restore():
        if native._native_forward is not observed:
            raise RuntimeError('Native trace wrapper changed before restoration')
        native._native_forward = original
    return restore
