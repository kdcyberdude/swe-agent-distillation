"""Change only the owned global primal; preserve the current complete VJP."""
import hashlib
import inspect

import small_sft_gradient_layout as current
import small_sft62_frost_forward as candidate


def build(torch, **kwargs):
    result = current.build(torch, **kwargs)
    state = dict(enabled=torch.cuda.get_device_capability()[0] == 12, calls=0,
        scope='Only full global BF16/F32 D512 primal on SM120; native full score/dP/dQ/dK/dV, prefix order, casts and shared-KV reduction retained.')
    if state['enabled']:
        stream = inspect.getclosurevars(result.forward).nonlocals['stream']
        native = stream.forward
        state['original_forward_source_sha256'] = hashlib.sha256(inspect.getsource(native).encode()).hexdigest()
        def forward(t, query, key, value, **options):
            if options != dict(tile=64, columns=64, warps=8):
                raise ValueError('Exact original native primal call contract required')
            state['calls'] += 1
            return candidate.forward(t, query, key, value)
        stream.forward = forward
    result.proof['FROST_primal'] = state
    return result
