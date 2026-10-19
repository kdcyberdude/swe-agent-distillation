"""Observe native layer34 operands; retain sampled inputs and state hashes only."""
from contextlib import contextmanager
from functools import wraps
import hashlib
import json


ROLES = ('input_layernorm', 'pre_feedforward_layernorm',
         'post_attention_layernorm', 'post_feedforward_layernorm',
         'post_per_layer_input_norm')


class Capture:
    def __init__(self, torch):
        self.torch = torch
        self.values = {}
        self.shapes = {}
        self.handles = []
        self.indices = None
        self.retired = False

    def take(self, name, value):
        if name in self.values:
            return
        assert value.dtype == self.torch.bfloat16 and value.shape[-1] == 1536
        self.shapes[name] = list(value.shape)
        # Copy first, then sample on CPU: observation needs no CUDA scratch.
        cpu = value.detach().cpu().contiguous()
        if value.ndim == 3:
            assert value.shape[0] == 1
            if self.indices is None:
                self.indices = self.torch.linspace(0, value.shape[1]-1,
                    min(1024, value.shape[1])).long()
            cpu = cpu.index_select(1, self.indices)
        else:
            assert value.ndim == 1
        self.values[name] = cpu.clone()

    def gradient(self, name):
        def record(value):
            self.take(name, value)
            if self.complete():
                self.close()
            return None
        return record

    def norm(self, role):
        def observe(module, inputs, output):
            if role+'.X' in self.values:
                return None
            x, = inputs
            assert x.requires_grad and output.requires_grad
            self.take(role+'.X', x)
            self.take(role+'.W', module.weight)
            self.take(role+'.Y', output)
            self.handles.extend((x.register_hook(self.gradient(role+'.dX')),
                                 output.register_hook(self.gradient(role+'.G'))))
            return None
        return observe

    def gate(self, module, inputs):
        self.take('PLE.residual', inputs[0])
        return None

    def complete(self):
        expected = {role+'.'+key for role in ROLES for key in ('X','W','Y','G','dX')}
        return set(self.values) == expected | {'PLE.residual'}

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.retired = True


@contextmanager
def binding(torch, gemma, *, output, rank, observe=True):
    import training_state
    capture = Capture(torch) if rank == 2 and observe else None
    original_init = gemma.Gemma4TextDecoderLayer.__init__
    original_record = training_state.tensor_record
    original_save = training_state.save_file
    skipped = []

    @wraps(original_init)
    def initialize(layer, config, layer_idx):
        original_init(layer, config, layer_idx)
        if capture is not None and layer_idx == 34:
            assert not layer.enable_moe_block and layer.hidden_size_per_layer_input
            for role in ROLES:
                capture.handles.append(getattr(layer, role).register_forward_hook(capture.norm(role)))
            capture.handles.append(layer.per_layer_input_gate.register_forward_pre_hook(capture.gate))

    def record(value):
        local, metadata = original_record(value)
        metadata['sha256'] = hashlib.sha256(local.reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()
        return local, metadata

    def save(tensors, filename, *args, **kwargs):
        if filename.endswith('.training-state.safetensors'):
            assert len(tensors) == 400
            skipped.append(dict(filename=filename, tensors=len(tensors),
                bytes=sum(t.numel()*t.element_size() for t in tensors.values())))
            return None
        return original_save(tensors, filename, *args, **kwargs)

    gemma.Gemma4TextDecoderLayer.__init__ = initialize
    training_state.tensor_record = record
    training_state.save_file = save
    state = dict(rank=rank, diagnostic=True)
    try:
        yield state
    finally:
        assert gemma.Gemma4TextDecoderLayer.__init__ is initialize
        assert training_state.tensor_record is record and training_state.save_file is save
        gemma.Gemma4TextDecoderLayer.__init__ = original_init
        training_state.tensor_record = original_record
        training_state.save_file = original_save
        if capture is not None:
            complete = capture.complete()
            capture.close()
            original_save(capture.values, str(output/'residual-rms-actual.safetensors'))
            state.update(complete=complete, hooks_retired=capture.retired,
                full_shapes=capture.shapes,
                sampled_indices=capture.indices.tolist() if capture.indices is not None else [],
                layer=34, capture='First genuine native warm update; sampled rows are numerical evidence only')
        state.update(state_binary_exports_skipped=skipped, restored=True)
        (output/f'rank{rank}.residual-rms-capture.json').write_text(json.dumps(state,indent=2)+'\n')
