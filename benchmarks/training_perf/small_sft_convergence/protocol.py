"""Pinned E2B text SFT recipe and wall-time checkpoint boundaries; CPU only."""
import ast
import hashlib
import json
from pathlib import Path

NOTEBOOK_SHA = '20f6c91aca129f51a0d82495741276375c455e38457c2b3caf63b67d5cbee69c'
HORIZON = 10000
TRAIN_SECONDS = 900
PERIOD = 600


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write(path, value):
    path = Path(path)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=json_dtype) + '\n')
    temporary.replace(path)


def json_dtype(value):
    if type(value).__module__ == 'torch' and type(value).__name__ == 'dtype':
        return str(value)
    raise TypeError('Unexpected non-JSON metadata: ' + type(value).__name__)


def notebook_config(path):
    if sha(path) != NOTEBOOK_SHA:
        raise ValueError('The selected E2B text notebook bytes changed')
    notebook = json.loads(Path(path).read_text())
    calls = []
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        source = ''.join(cell['source'])
        if 'args = SFTConfig(' not in source:
            continue
        tree = ast.parse(source)
        calls.extend(node for node in ast.walk(tree) if isinstance(node, ast.Call)
                     and isinstance(node.func, ast.Name) and node.func.id == 'SFTConfig')
    if len(calls) != 1:
        raise ValueError('Expected one literal notebook SFTConfig')
    return {item.arg: ast.literal_eval(item.value) for item in calls[0].keywords}


def configuration(path, output, pilot=False):
    values = notebook_config(path)
    if values != dict(dataset_text_field='text', per_device_train_batch_size=1,
            gradient_accumulation_steps=4, warmup_steps=5, max_steps=60,
            learning_rate=2e-4, logging_steps=1, optim='adamw_8bit', weight_decay=.001,
            lr_scheduler_type='linear', seed=3407, report_to='none'):
        raise ValueError('Unexpected default notebook recipe')
    values.update(output_dir=str(output), max_steps=60 if pilot else HORIZON,
                  save_strategy='no', disable_tqdm=True)
    return values


def boundary(prior):
    return (int(prior // PERIOD) + 1) * PERIOD


def finished(plan, updates, elapsed):
    if plan['pilot_steps']:
        return updates >= plan['pilot_steps']
    return elapsed - plan['prior_training_seconds'] >= plan['segment_seconds']


def token_count(example):
    return sum(value != -100 for value in example['labels'][1:])


def corpus_digest(rows):
    digest = hashlib.sha256()
    for row in rows:
        digest.update(json.dumps({key: row[key] for key in ('input_ids', 'labels')},
                                 separators=(',', ':')).encode() + b'\n')
    return digest.hexdigest()
