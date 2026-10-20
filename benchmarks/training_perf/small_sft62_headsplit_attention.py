"""FROST on SM120 plus the screened full-work sixteen-warp primal on SM89."""
import hashlib
import inspect

import small_sft62_frost_attention as current
import small_sft62_headsplit_w16 as candidate


def build(torch, **kwargs):
    result = current.build(torch, **kwargs)
    state = dict(enabled=torch.cuda.get_device_capability()[0] == 8, calls=0,
        kernel_source_sha256=hashlib.sha256(candidate.text.encode()).hexdigest(),
        scope='SM89 full D512 QK/PV, G2/M64/N64/16warps, mixed query storage. Every native full backward product remains unchanged.')
    if state['enabled']:
        stream = inspect.getclosurevars(result.forward).nonlocals['stream']
        state['original_forward_kernel_source_sha256'] = hashlib.sha256(stream.SOURCE.encode()).hexdigest()
        def forward(t, query, key, value, **options):
            if options != dict(tile=64, columns=64, warps=8):
                raise ValueError('Exact original native primal call contract required')
            y, lse, launch = candidate.forward(t, query, key, value)
            if state['calls'] == 0:
                state['compiled'] = dict(shared_bytes=launch.metadata.shared,
                    registers=launch.n_regs, spills=launch.n_spills,
                    cubin_sha256=hashlib.sha256(launch.asm['cubin']).hexdigest())
            state['calls'] += 1
            return y, lse
        stream.forward = forward
    result.proof['headsplit_primal'] = state
    return result
