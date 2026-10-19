"""Fresh QAT serial reference and paired batched functional evaluation.

This is a quality gate, separate from the timed ADK workload. Answers and
HumanEval tests are read by the host grader and never enter HTTP payloads.
"""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import threading
import time

from inference_adk_qat_run import MODEL, run
from inference_adk_request_screen import post, sha
from inference_bench import write
from inference_quality import code_answer, datasets, numeric_answer, sandbox
from inference_adk_qat_quality_stats import assess


COUNTS = dict(gsm8k=1319, humaneval=164, retrieval=18)
CAPS = dict(gsm8k=512, humaneval=1024, retrieval=128)


def inputs(spec):
    data = datasets(spec)
    if {key: len(rows) for key, rows in data.items()} != COUNTS:
        raise ValueError('Require the unchanged full1501-example corpus')
    path = Path(spec['requests'])
    if sha(path) != spec['requests_sha256']:
        raise ValueError('Frozen functional prompt IDs changed')
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    expected = {(kind, index) for kind, count in COUNTS.items() for index in range(count)}
    if len(rows) != len(expected) or {(r['dataset'], r['index']) for r in rows} != expected:
        raise ValueError('Incomplete or duplicate functional inputs')
    if any(not r['prompt_token_ids'] or len(r['prompt_token_ids']) >= 32768 for r in rows):
        raise ValueError('Functional input exceeds32K or is empty')
    return data, rows


def payload(model, row):
    return dict(model=model, prompt=row['prompt_token_ids'], add_special_tokens=False,
        temperature=0., seed=42, max_tokens=min(CAPS[row['dataset']], 32768 - len(row['prompt_token_ids'])),
        return_token_ids=True)


def balanced_order(rows):
    # Frozen files are grouped by replica. Interleave them without changing
    # order within any replica, so blocked slots cannot starve the other GPUs.
    buckets = [deque(r for r in rows if r['index'] % 6 == rank) for rank in range(6)]
    result = []
    while any(buckets):
        result.extend(bucket.popleft() for bucket in buckets if bucket)
    return result


def summary(records, expected, mode):
    complete = len(records) == len(expected) and {(r['dataset'], r['index']) for r in records} == expected
    losses = [dict(dataset=r['dataset'], index=r['index']) for r in records
              if r.get('reference_passed') and not r['passed']]
    paired = assess(records, COUNTS) if mode == 'candidate' else None
    return dict(mode=mode, model=MODEL, complete=complete, examples=len(records), newly_incorrect_cases=losses,
        paired_quality=paired, paired_quality_passed=bool(paired and paired['paired_quality_passed']),
        scores={kind: dict(correct=sum(r['passed'] for r in records if r['dataset'] == kind), total=count)
                for kind, count in COUNTS.items()}, promoted=False, valid_600second_window=False,
        scope='Full frozen functional corpus, same physical GPU per example, greedy42 and original natural-stop caps. '
              'Fresh QAT reference only; this does not measure ADK task accuracy or sustained performance.')


def campaign(spec, config, directory):
    quality = spec['quality']
    data, rows = inputs(quality)
    rows = balanced_order(rows)
    mode = quality['mode']
    if mode not in ('reference', 'candidate'):
        raise ValueError('Unknown quality evaluation mode')
    reference = {}
    if mode == 'candidate':
        path = Path(quality['reference'])
        if sha(path) != quality['reference_sha256']:
            raise ValueError('Fresh QAT reference changed')
        reference = {(r['dataset'], r['index']): r for r in (json.loads(line) for line in path.read_text().splitlines())}
        if len(reference) != sum(COUNTS.values()) or set(reference) != {(r['dataset'], r['index']) for r in rows}:
            raise ValueError('Require a complete fresh QAT reference')
        if any(r['model'] != MODEL or r['checkpoint_sha256'] != spec['checkpoint_files']['model.safetensors']['sha256']
               or r['rank'] != row['index'] % 6
               or r['prompt_token_ids'] != row['prompt_token_ids']
               or r['request'] != payload(MODEL, row)
               for row in rows for r in (reference[row['dataset'], row['index']],)):
            raise ValueError('Reference checkpoint, inputs, routing or generation policy differs')
    root = directory / 'functional'
    root.mkdir()
    concurrency = 1 if mode == 'reference' else spec['batch_size_per_gpu']
    slots = [threading.Semaphore(concurrency) for _ in range(6)]
    expected = {(r['dataset'], r['index']) for r in rows}
    records = []
    started = time.monotonic()
    with (root / 'requests.jsonl').open('w') as requests, (root / 'outputs.jsonl').open('w') as outputs:
        def execute(row):
            rank = row['index'] % 6
            with slots[rank]:
                before = time.monotonic_ns()
                reply = post(config['port'], 'v1/completions', payload(MODEL, row), rank)
                return row, reply, before, time.monotonic_ns()
        for row in rows:
            requests.write(json.dumps(dict(dataset=row['dataset'], index=row['index'], rank=row['index'] % 6,
                                            payload=payload(MODEL, row))) + '\n')
        requests.flush()
        with ThreadPoolExecutor(max_workers=6 * concurrency) as pool:
            futures = [pool.submit(execute, row) for row in rows]
            for future in as_completed(futures):
                row, reply, before, after = future.result()
                choice = reply['choices'][0]
                if (len(reply['choices']) != 1 or not choice.get('token_ids')
                        or reply['usage']['prompt_tokens'] != len(row['prompt_token_ids'])
                        or reply['usage']['completion_tokens'] != len(choice['token_ids'])
                        or reply['usage']['prompt_tokens'] + reply['usage']['completion_tokens'] > 32768):
                    raise ValueError('Incomplete functional reply or changed prompt/context usage')
                kind, index = row['dataset'], row['index']
                task, text = data[kind][index], choice['text']
                if kind == 'humaneval':
                    passed = sandbox(code_answer(text, task), task, quality['docker_image'])
                else:
                    answer = numeric_answer(text)
                    passed = answer is not None and answer == numeric_answer(task['answer'])
                record = dict(dataset=kind, index=index, model=MODEL, rank=index % 6,
                    prompt_token_ids=row['prompt_token_ids'], request=payload(MODEL, row),
                    checkpoint_sha256=spec['checkpoint_files']['model.safetensors']['sha256'],
                    passed=passed, reply=reply, before_ns=before, after_ns=after)
                if reference:
                    old = reference[kind, index]
                    record.update(reference_passed=old['passed'],
                        token_identical=choice['token_ids'] == old['reply']['choices'][0]['token_ids'])
                outputs.write(json.dumps(record) + '\n')
                outputs.flush()
                records.append(record)
    result = summary(records, expected, mode)
    result['wall_seconds'] = time.monotonic() - started
    write(root / 'summary.json', result)
    write(directory / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    inputs(spec['quality'])  # Validate frozen data before admitting CUDA work.
    run(args, functional_campaign=lambda config, directory: campaign(spec, config, directory))
