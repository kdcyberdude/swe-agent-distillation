"""Port the qualified saved-layer selection to the matching NF4 notebook.

NF4 projection arithmetic, LoRA and optimizer stay in the notebook runtime.
This port removes checkpoint replay for the same15 saved decoder layers.
It is separate from the QAT-specific grouped Marlin projection reuse.
"""
from contextlib import ExitStack

SAVED = tuple(next((i for i in range(start, start+4) if i % 6 == 5 and start < 40), start+3)
              for start in range(0, 60, 4))


def device_map(config):
    text = config.get('text_config', config)
    if text['num_hidden_layers'] != 60 or text['hidden_size'] != 5376:
        raise ValueError('The measured Gemma4 31B layout is required')
    # The measured default puts only unused vision layers on fast GPUs0/1.
    # Three32GB5090s can hold all frozen NF4 text weights and the saved graphs.
    # Keep the same six-card reservation; the4090s retain unused vision weights.
    return {'model.vision_tower': 2, 'model.embed_vision': 2,
            'model.language_model.embed_tokens': 0, 'lm_head': 0,
            'model.language_model.norm': 5, 'model.language_model.rotary_emb': 5,
            **{'model.language_model.layers.'+str(i): (0 if i < 20 else 1 if i < 40 else 5)
               for i in range(60)}}


def direct(counters, index):
    def call(operation, *args, **kwargs):
        counters[str(index)] += 1
        return operation(*args, **kwargs)
    return call


def bounded_direct(counters, fallbacks, index, original):
    operation = direct(counters, index)
    def call(function, *args, **kwargs):
        # A6578-token global attention replay needed a5.16GiB temporary in
        # the retained baseline failure. Keep long graphs checkpointed.
        if args[0].shape[-2] > 1024:
            fallbacks[str(index)] += 1
            return original(function, *args, **kwargs)
        return operation(function, *args, **kwargs)
    return call


class Binding:
    def __init__(self, model, result):
        self.model = model
        self.stack = ExitStack()
        self.active = False
        texts = [module for module in model.modules() if hasattr(module, 'layers')
                 and len(module.layers) == 60
                 and type(module.layers[0]).__name__ == 'Gemma4TextDecoderLayer']
        if len(texts) != 1:
            raise ValueError('Expected one Gemma4 60-layer text decoder')
        self.text = texts[0]
        self.stats = dict(saved_layer_indices=list(SAVED), direct_calls={str(i): 0 for i in SAVED},
            long_sequence_checkpoint_calls={str(i): 0 for i in SAVED}, saved_graph_max_tokens=1024,
            arithmetic_changed=False, nf4_projection_reuse=False,
            text_compute_physical_gpus=[0, 1, 5], reserved_physical_gpus=list(range(6)),
            scope='Fast5090 text placement and saved graph selection port; original QAT Marlin reuse cannot reinterpret NF4 weights')
        result['optimization'] = self.stats

    def activate(self):
        if self.active:
            raise RuntimeError('Checkpoint selection is already active')
        for index in SAVED:
            layer = self.text.layers[index]
            if not layer.gradient_checkpointing or not callable(layer._gradient_checkpointing_func):
                raise ValueError('Trainer did not enable decoder checkpointing')
            original = layer._gradient_checkpointing_func
            layer._gradient_checkpointing_func = bounded_direct(self.stats['direct_calls'],
                self.stats['long_sequence_checkpoint_calls'], index, original)
            self.stack.callback(setattr, layer, '_gradient_checkpointing_func', original)
        self.active = True

    def close(self):
        self.stack.close()
        self.stats['restored'] = True


def install(model, result):
    return Binding(model, result)
