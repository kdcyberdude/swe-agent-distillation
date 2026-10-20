"""Source-gated native head-constructor observation; no tensor arithmetic."""
import hashlib
import json
import os
from pathlib import Path

NATIVE_SHA = '6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f'
KIND = 'native_head_constructor_readback'
OVERRIDES = dict(head_dtype='float32', text_config=dict(head_dtype='float32'))


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def frame(processor, config):
    model = config.model_config
    return dict(type=KIND, pid=os.getpid(), rank=config.parallel_config.data_parallel_rank,
        model_dtype=str(model.dtype), configured_head_dtype=str(model.head_dtype),
        actual_head_dtype=str(processor.head_dtype), quantization=model.quantization,
        hf_model_type=model.hf_config.model_type,
        hf_head_dtype=getattr(model.hf_config, 'head_dtype', None),
        vocab_size=processor.vocab_size, scale=processor.scale, soft_cap=processor.soft_cap,
        constructor_source_sha256=NATIVE_SHA, observer_source_sha256=sha(__file__))


def install(processor, source, get_config, emit):
    if sha(source) != NATIVE_SHA:
        raise ValueError('Native LogitsProcessor source changed')
    original = processor.__init__

    def observed(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        emit(frame(self, get_config()))
        return result

    processor.__init__ = observed


def readback(text, observer_sha256):
    rows = []
    for line in text.splitlines():
        if KIND in line and '{' in line:
            row = json.loads(line[line.index('{'):])
            if row.get('type') == KIND:
                rows.append(row)
    if len(rows) != 12:
        raise ValueError('Require exactly six native target and six draft constructors')
    ranks = {}
    for row in rows:
        if (type(row['rank']) is not int or row['rank'] not in range(6)
                or type(row['pid']) is not int or row['pid'] <= 0
                or row['model_dtype'] != 'torch.bfloat16'
                or row['constructor_source_sha256'] != NATIVE_SHA
                or row['observer_source_sha256'] != observer_sha256):
            raise ValueError('Wrong native source, BF16 body or physical rank readback')
        role = 'target' if row['quantization'] == 'compressed-tensors' else 'draft'
        dtype = 'torch.float32' if role == 'target' else 'torch.bfloat16'
        if row['actual_head_dtype'] != dtype or row['configured_head_dtype'] != dtype:
            raise ValueError('Actual target/draft head dtype changed')
        if role == 'target':
            if (row['hf_head_dtype'] != 'float32' or row['vocab_size'] != 262144
                    or row['scale'] != 1. or row['soft_cap'] != 30.):
                raise ValueError('Native target head scope or softcap changed')
        elif row['quantization'] is not None:
            raise ValueError('Native draft must remain unquantized BF16')
        pair = ranks.setdefault(row['rank'], {})
        if role in pair:
            raise ValueError('Duplicate target/draft constructor on a rank')
        pair[role] = row
    if (set(ranks) != set(range(6)) or any(set(pair) != {'target', 'draft'}
            or pair['target']['pid'] != pair['draft']['pid'] for pair in ranks.values())
            or len({pair['target']['pid'] for pair in ranks.values()}) != 6):
        raise ValueError('Require six distinct workers, each with its own target/draft pair')
    return dict(passed=True, actual_target_FP32_draft_BF16_all_six=True, rows=rows,
        arithmetic_replaced=False, constructor_arguments_and_result_forwarded=True)
