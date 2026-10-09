"""Complete BF16 clone ledger for the pinned two-level checkpoint schedule.

The CPU callback proof observes initial chunks in forward order and two nested
replay passes in forward then reverse order. Replay LoRA values are omitted by
the v2 observer; selected rank3 native and boundary replay values stay bounded.
"""


def ledger(tokens, rank):
    if not 1024 < tokens <= 2048:
        raise ValueError('Pinned batch0 requires exactly two 1024-token chunks')
    chunks = [1024, tokens - 1024]
    records = {}

    def add(key, elements, required=True):
        if key in records:
            raise ValueError('Duplicate clone accounting key')
        records[key] = {'bound_bytes': elements * 2, 'required': required}

    add('layer9.q.lora_A.initial_weight', 32 * 5376)
    add('layer9.q.lora_B.initial_weight', 8192 * 32)
    add('qB.full_leaf_gradient', 8192 * 32)
    for call, size in enumerate(chunks):
        for module, inputs, outputs in (('A', 5376, 32), ('B', 32, 8192)):
            prefix = f'initial_forward.layer9.q.lora_{module}.call{call}'
            add(prefix + '.X', size * inputs)
            add(prefix + '.Y', size * outputs)
        prefix = f'initial_forward.layer9.q.lora_B.call{call}'
        add(prefix + '.actual_mm_gO', size * 8192)
        add(prefix + '.actual_chunk_weight_gradient', 8192 * 32)
    expected = 43648 * tokens + 2441216

    if rank == 3:
        for layer, query_width in ((9, 8192), (11, 16384)):
            for name, inputs, outputs in (
                ('input_norm', 5376, 5376), ('q', 5376, query_width),
                ('q_norm', query_width, query_width), ('attention', 5376, 5376)):
                for phase in ('initial_forward', 'checkpoint_recompute'):
                    prefix = f'{phase}.layer{layer}.{name}.call0'
                    required = phase == 'initial_forward'
                    add(prefix + '.X', tokens * inputs, required)
                    add(prefix + '.Y', tokens * outputs, required)
                    if required:
                        add(prefix + '.gX_accumulated', tokens * inputs)
                        add(prefix + '.gY', tokens * outputs)
        for phase, sequence in (
            ('initial_forward', chunks), ('checkpoint_recompute', chunks + chunks[::-1])):
            add(phase + '.native.layer9.weight', 8192 * 5376,
                phase == 'initial_forward')
            for call, size in enumerate(sequence):
                prefix = f'{phase}.native.layer9.q.call{call}'
                required = phase == 'initial_forward'
                add(prefix + '.X', size * 5376, required)
                add(prefix + '.Y', size * 8192, required)
                if required:
                    add(prefix + '.gO', size * 8192)
                    add(prefix + '.gI', size * 5376)
                    add(prefix + '.weight_at_original_matmul', 8192 * 5376)
        expected = 917120 * tokens + 354762752

    actual = sum(record['bound_bytes'] for record in records.values())
    if actual != expected:
        raise ValueError('Full per-record ledger differs from independent formula')
    return {'batch0_input_tokens': tokens, 'initial_chunk_tokens': chunks,
        'nested_replay_chunk_tokens': chunks + chunks[::-1],
        'records': records, 'full_bound_bytes': actual,
        'required_bytes': sum(r['bound_bytes'] for r in records.values() if r['required']),
        'optional_scope': 'Only checkpoint replay values may be absent if pinned nonreentrant early-stop ends before a forward return; unlisted keys or oversized records are rejected before cloning',
        'formula': '917120*T+354762752' if rank == 3 else '43648*T+2441216'}
