"""Retune native replica concurrency with fixed actor-history work before ADK."""
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
from pathlib import Path
import re
import threading
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from inference_adk_metrics_10m import parse_metrics
from inference_bench import write


def post(port, path, payload, rank=None, timeout=90):
    headers = {'Content-Type': 'application/json'}
    if rank is not None:
        headers['X-data-parallel-rank'] = str(rank)
    request = Request(f'http://127.0.0.1:{port}/{path}', data=json.dumps(payload).encode(), headers=headers)
    with urlopen(request, timeout=timeout) as response:
        data = response.read()
        return json.loads(data) if data else None


def metrics(port):
    with urlopen(f'http://127.0.0.1:{port}/metrics', timeout=5) as response:
        return parse_metrics(response.read().decode())


def per_rank(values, name):
    result = {}
    for key, value in values.items():
        if key.startswith('vllm:' + name + '{'):
            match = re.search(r'engine="(\d+)"', key)
            if match:
                result[int(match[1])] = value
    if set(result) != set(range(6)):
        raise ValueError('Missing six-replica metric: ' + name)
    return result


def select_batches(rows, limit):
    """Maximize measured aggregate rates within the concurrent-actor RAM cap."""
    choices = {rank: {} for rank in range(6)}
    for row in rows:
        for rank, value in enumerate(row['per_gpu']):
            if value['passed']:
                choices[rank].setdefault(row['batch'], []).append(value['tokens_per_second'])
    states = {0: (0., [])}
    for rank in range(6):
        following = {}
        for used, (score, batches) in states.items():
            for batch, rates in sorted(choices[rank].items()):
                total = used + batch
                candidate = (score + min(rates), batches + [batch])
                if total <= limit and (total not in following or candidate[0] > following[total][0]):
                    following[total] = candidate
        states = following
    if not states:
        raise ValueError('No stable per-GPU batch combination within the actor budget')
    return max(states.items(), key=lambda item: (item[1][0], -item[0]))[1][1]


def tune(config, directory, data_path, *, batches=(1, 2, 4, 8, 16), actor_limit=48, seconds=480):
    output = directory / 'batch_tuning'
    output.mkdir()
    data = json.loads(Path(data_path).read_text())
    prompts = [turn['prompt_token_ids'] for session in data['sessions'] for turn in session['turns']
               if 20000 <= len(turn['prompt_token_ids']) <= 32768 - 128]
    if not prompts:
        raise ValueError('Require retained actual long actor histories within32K')
    deadline = time.monotonic() + seconds
    rows = []
    request_count = max(batches)
    calls, replies = output / 'requests.jsonl', output / 'responses.jsonl'
    lock = threading.Lock()

    def phase(batch, repeat):
        post(config['port'], 'reset_prefix_cache', {})
        before = metrics(config['port'])
        initial = per_rank(before, 'num_preemptions_total')
        peak = per_rank(before, 'kv_cache_usage_perc')
        running = {rank: 0 for rank in range(6)}
        stopped = threading.Event()
        observer_errors = []
        def observe():
            while not stopped.wait(.2):
                try:
                    sample = metrics(config['port'])
                    kv = per_rank(sample, 'kv_cache_usage_perc')
                    active = per_rank(sample, 'num_requests_running')
                    for rank in range(6):
                        peak[rank] = max(peak[rank], kv[rank])
                        running[rank] = max(running[rank], active[rank])
                except Exception as error:
                    observer_errors.append(type(error).__name__)
        observer = threading.Thread(target=observe, daemon=True)
        observer.start()
        salt = uuid4().hex
        def gpu(rank):
            count = batch if repeat == 'warmup' else request_count
            def execute(index):
                if time.monotonic() >= deadline:
                    raise TimeoutError('Batch calibration exhausted its bounded budget')
                prompt = prompts[index % len(prompts)]
                payload = dict(model=config['model'], prompt=prompt, add_special_tokens=False,
                    max_tokens=128, min_tokens=128, ignore_eos=True, temperature=0., seed=42,
                    return_token_ids=True, cache_salt=f'{salt}-{rank}-{index}')
                start = time.monotonic()
                with lock, calls.open('a') as stream:
                    stream.write(json.dumps(dict(batch=batch, repeat=repeat, rank=rank, index=index,
                        prompt_index=index % len(prompts), prompt_tokens=len(prompt),
                        payload={key:value for key,value in payload.items() if key != 'prompt'})) + '\n')
                reply = post(config['port'], 'v1/completions', payload, rank,
                             timeout=max(1, min(90, deadline - time.monotonic())))
                stop = time.monotonic()
                if reply['usage']['completion_tokens'] != 128 or reply['usage']['prompt_tokens'] != len(prompt):
                    raise ValueError('Batch screen did not preserve fixed token work')
                with lock, replies.open('a') as stream:
                    stream.write(json.dumps(dict(batch=batch, repeat=repeat, rank=rank, index=index,
                                                 start=start, stop=stop, reply=reply)) + '\n')
                return start, stop
            with ThreadPoolExecutor(max_workers=batch) as pool:
                timings = list(pool.map(execute, range(count)))
            return count * 128 / (max(row[1] for row in timings) - min(row[0] for row in timings))
        try:
            with ThreadPoolExecutor(max_workers=6) as pool:
                rates = list(pool.map(gpu, range(6)))
        finally:
            stopped.set()
            observer.join(timeout=6)
        after = per_rank(metrics(config['port']), 'num_preemptions_total')
        per_gpu = [dict(tokens_per_second=rates[rank], preemptions=after[rank] - initial[rank],
            peak_KV_fraction=peak[rank], peak_running=running[rank],
            passed=not observer_errors and running[rank] > 0 and after[rank] == initial[rank] and
                   peak[rank] * 32768 / min(map(len, prompts)) <= .9) for rank in range(6)]
        return dict(batch=batch, repeat=repeat, per_gpu=per_gpu, observer_errors=observer_errors)

    for batch in batches:
        if time.monotonic() >= deadline:
            break
        current = []
        try:
            phase(batch, 'warmup')
            for repeat in range(2):
                current.append(phase(batch, repeat))
        except Exception as error:
            write(output / 'failure.json', dict(batch=batch, error=type(error).__name__, message=str(error)))
            with urlopen(f'http://127.0.0.1:{config["port"]}/health', timeout=5):
                pass
            if not rows:
                raise
            break
        # Both repeats must pass; a rejected repeat rejects this batch on that GPU.
        for rank in range(6):
            passed = all(row['per_gpu'][rank]['passed'] for row in current)
            for row in current:
                row['per_gpu'][rank]['passed'] = passed
        rows.extend(current)
        write(output / 'progress.json', rows)
    selected = select_batches(rows, actor_limit)
    report = dict(selected_per_gpu=selected, global_actor_limit=actor_limit, phases=rows,
        model=config['model'], context_length=config['context_length'], image_id=config['serving_image_id'],
        vllm_extra_args=config.get('vllm_extra_args', []),
        input_data_path=str(data_path), input_data_sha256=hashlib.sha256(Path(data_path).read_bytes()).hexdigest(),
        prompt_range=[min(map(len, prompts)), max(map(len, prompts))], output_tokens_per_request=128,
        scope='Fresh fixed-work native API calibration using retained actor prompts; independent of final ADK600s. '
              'No functional-quality or model-optimization promotion claim. Conservative two-repeat rates and full32K KV headroom. '
              'Request prompt_index selects from the ordered20000..32640-token histories in the pinned input file.')
    write(output / 'selection.json', report)
    post(config['port'], 'reset_prefix_cache', {})
    return selected
