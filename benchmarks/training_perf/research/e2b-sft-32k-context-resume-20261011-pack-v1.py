"""Default-off, stdlib-only 32K packed SFT semantic reference; never launches training."""
import argparse
import hashlib
import json
from pathlib import Path

CONTEXT = 32768


def pack(examples, context=CONTEXT, pad_id=0):
    """Stable next-fit packing. Preserve documents intact; pad the tail, never truncate."""
    packs, current, used = [], [], 0
    for index, example in enumerate(examples):
        ids = example['input_ids']
        start = example['loss_start']
        if not 0 < start < len(ids) <= context:
            raise ValueError('Need nonempty intact document, prefix, and target within context')
        if example.get('target_tokens', len(ids) - start) != len(ids) - start:
            raise ValueError('Target count mismatch')
        if used + len(ids) > context:
            packs.append(materialize(current, context, pad_id))
            current, used = [], 0
        current.append((index, example))
        used += len(ids)
    if current:
        packs.append(materialize(current, context, pad_id))
    return packs


def materialize(documents, context, pad_id):
    ids, position_ids, document_ids, targets, spans = [], [], [], [], []
    for number, example in documents:
        offset, n = len(ids), len(example['input_ids'])
        ids.extend(example['input_ids'])
        position_ids.extend(range(n))
        document_ids.extend([number] * n)
        targets.extend(range(offset + example['loss_start'], offset + n))
        spans.append({'document_index': number, 'start': offset, 'end': offset + n,
                      'loss_start': offset + example['loss_start'], 'source': example.get('source'),
                      'original_objective': example.get('original_objective')})
    real = len(ids)
    ids.extend([pad_id] * (context - real))
    position_ids.extend([0] * (context - real))
    document_ids.extend([-1] * (context - real))
    return dict(input_ids=ids, position_ids=position_ids, document_ids=document_ids,
                target_positions=targets, spans=spans, real_tokens=real,
                context_tokens=context, target_tokens=len(targets))


def visible(packed, query, key, window=None):
    """True means visible. A padded query attends only itself to avoid all-masked NaNs."""
    qdoc, kdoc = packed['document_ids'][query], packed['document_ids'][key]
    if qdoc == -1:
        return query == key
    return qdoc == kdoc and key <= query and (window is None or query - key < window)


def useful_pairs(packed, window=None):
    total = 0
    for span in packed['spans']:
        n = span['end'] - span['start']
        w = min(n, window) if window else n
        total += w * (w + 1) // 2 + (n - w) * w
    return total


def proof():
    examples = [dict(input_ids=[11,12,13], loss_start=1),
                dict(input_ids=[21,22,23,24], loss_start=2)]
    packed, = pack(examples, context=9)
    assert packed['target_positions'] == [1,2,5,6]
    assert packed['position_ids'] == [0,1,2,0,1,2,3,0,0]
    assert [(packed['input_ids'][p-1], packed['input_ids'][p]) for p in packed['target_positions']] == [(11,12),(12,13),(22,23),(23,24)]
    for window in (None, 1, 2, 512):
        counted = 0
        for q in range(9):
            assert any(visible(packed,q,k,window) for k in range(9))
            for k in range(9):
                if q < 7 and visible(packed,q,k,window):
                    counted += 1
                    assert packed['document_ids'][q] == packed['document_ids'][k]
                    assert k <= q
        assert counted == useful_pairs(packed, window)
    assert len(pack(examples, context=4)) == 2
    try:
        pack(examples, context=3)
    except ValueError:
        pass
    else:
        raise AssertionError('Overlength document accepted')
    return {'passed': True, 'scope': 'CPU packing, document isolation, target shift, positions, pair counts; no tensor/runtime qualification'}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--enable-packed-reference', action='store_true')
    args = p.parse_args()
    result = {'semantic_proof': proof(), 'runtime_qualified': False}
    if args.inputs:
        if not args.enable_packed_reference or not args.output:
            p.error('Materialization requires explicit --enable-packed-reference and --output')
        if args.inputs.stat().st_size > 32 * 2**20:
            raise ValueError('Input exceeds 32 MiB metadata budget')
        raw = args.inputs.read_bytes()
        fixture = json.loads(raw)
        examples = []
        for batch_index, batch in enumerate(fixture.get('batches', [fixture])):
            denominator = batch['global_target_tokens']
            if denominator != sum(len(e['input_ids']) - e['loss_start'] for e in batch['examples']):
                raise ValueError('Original global objective denominator mismatch')
            for example_index, example in enumerate(batch['examples']):
                examples.append({**example, 'original_objective': {
                    'batch_index': batch_index, 'example_index': example_index,
                    'normalization': 'global_supervised_token_mean',
                    'global_target_tokens': denominator,
                    'per_target_weight_before_ddp_world_factor': 1 / denominator,
                    'per_example_total_weight': (len(example['input_ids']) - example['loss_start']) / denominator}})
        packs = pack(examples)
        result.update(format='sft_packed_reference_v1', source_sha256=hashlib.sha256(raw).hexdigest(),
                      context=CONTEXT, packs=packs, preserves_original_update_grouping=False,
                      training_requires_explicit_new_cohort_or_restored_original_grouping=True,
                      note='Metadata reference only. Existing sft.py cannot consume this schema. Not evidence of a true 32K document.')
        with args.output.open('x') as f:
            json.dump(result, f)
            f.write('\n')
        print(json.dumps({'output': str(args.output), 'packs': len(packs),
                          'real_tokens': [x['real_tokens'] for x in packs],
                          'target_tokens': sum(x['target_tokens'] for x in packs),
                          'semantic_proof': result['semantic_proof']}))
    else:
        print(json.dumps(result))


if __name__ == '__main__':
    main()
