"""Default-off retirement of unconsumed shared-KV references in the large fit check.

Only for the original no-sharing, no-cache decoder diagnostic whose returned
shared state is not consumed. Small Gemma shares KV and cannot use this binding.
"""
from contextlib import contextmanager


@contextmanager
def binding(policy, *, enabled=False):
    model = policy.text_model
    layers = model.layers
    if (not enabled or model.config.num_kv_shared_layers != 0 or len(layers) != 60
            or not model.training or any(layer.self_attn.is_kv_shared_layer for layer in layers)):
        raise ValueError('Original large60-layer training diagnostic without KV sharing')
    storing = [layer.self_attn for layer in layers if layer.self_attn.store_full_length_kv]
    if [attention.layer_idx for attention in storing] != [58, 59]:
        raise ValueError('Exactly the two unused final local/global KV stores')
    for attention in storing:
        attention.store_full_length_kv = False
    try:
        yield
    finally:
        for attention in storing:
            if attention.store_full_length_kv is not False:
                raise ValueError('Owned unused-KV flag changed')
            attention.store_full_length_kv = True


if __name__ == '__main__':
    print('{"default_off":true,"framework_imports":0,"GPU_calls":0}')
