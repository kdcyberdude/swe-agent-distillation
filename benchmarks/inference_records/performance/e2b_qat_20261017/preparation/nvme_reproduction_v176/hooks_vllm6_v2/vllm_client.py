"""Retained synthetic prefill/decode traffic for hardware fault isolation."""
import asyncio
import json
import os
from pathlib import Path
import random
import time
import aiohttp

OUT = Path('/evidence')
MODEL = 'gemma-4-e2b-it-qat-w4a16-ct'


async def main():
    seconds = int(os.environ.get('DIAGNOSTIC_SECONDS', '120'))
    if seconds not in (120, 600):
        raise ValueError('Undeclared diagnostic duration')
    completed = errors = cancelled = submitted = 0
    stop = asyncio.Event()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=850),
            connector=aiohttp.TCPConnector(limit=768)) as session:
        deadline = time.monotonic() + 800
        while time.monotonic() < deadline:
            try:
                async with session.get('http://127.0.0.1:8000/health', timeout=aiohttp.ClientTimeout(total=2)) as response:
                    if response.status == 200:
                        break
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            await asyncio.sleep(1)
        else:
            raise TimeoutError('vLLM readiness deadline')
        started = time.time()
        (OUT / 'ready.json').write_text(json.dumps({'unix': started}) + '\n')
        trace = (OUT / 'model_calls.jsonl').open('x')
        def record(value):
            trace.write(json.dumps(dict(unix=time.time(), **value), separators=(',', ':')) + '\n')
            trace.flush()

        async def lane(index):
            nonlocal completed, errors, cancelled, submitted
            iteration = 0
            while not stop.is_set():
                request_id = f'{index}-{iteration}'
                rng = random.Random(42 + index + 768 * iteration)
                body = {'model': MODEL, 'prompt': [2] + [rng.randrange(1000, 20000) for _ in range(8191)],
                        'max_tokens': 512, 'temperature': 0, 'seed': 42, 'ignore_eos': True}
                record({'type': 'start', 'id': request_id, 'request': body})
                submitted += 1
                try:
                    async with session.post('http://127.0.0.1:8000/v1/completions', json=body,
                            headers={'X-data-parallel-rank': str(index // 128)}) as response:
                        raw = await response.text()
                        record({'type': 'finish', 'id': request_id, 'status': response.status, 'response': raw})
                        if response.status != 200:
                            errors += 1
                            stop.set()
                            return
                        completed += 1
                except asyncio.CancelledError:
                    cancelled += 1
                    record({'type': 'cancelled_at_test_end', 'id': request_id})
                    raise
                except Exception as exc:
                    errors += 1
                    record({'type': 'error', 'id': request_id, 'error': str(exc)})
                    stop.set()
                    return
                iteration += 1

        tasks = [asyncio.create_task(lane(i)) for i in range(768)]
        try:
            await asyncio.wait_for(stop.wait(), timeout=seconds)
        except asyncio.TimeoutError:
            pass
        finally:
            stop.set()
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            trace.close()
        result = dict(start_unix=started, end_unix=time.time(), submitted=submitted, completed=completed,
                      errors=errors, cancelled_at_boundary=cancelled, concurrency=768, requested_seconds=seconds,
                      prompt_tokens=8192, output_limit=512,
                      purpose='Synthetic hardware reproduction only; no task accuracy or MFU qualification.')
        (OUT / 'client_summary.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result), flush=True)
        if errors:
            raise RuntimeError('Inference request failed')


if __name__ == '__main__':
    asyncio.run(main())
