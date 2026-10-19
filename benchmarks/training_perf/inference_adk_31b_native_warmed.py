"""Unchanged six-agent native policy:300s growing histories, then600s measured."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import inference_adk_31b_native_parallel as native
from inference_adk_quality_counter_budget import run_with_quality_counter_budget

WARMUP, WINDOW = 300, 600
NATIVE_CONFIGURE = native.pipeline.configure


def campaign(selected, config, directory, worker, *, clock=time.monotonic):
    start = clock()
    deadline = start+WARMUP+WINDOW
    tasks, lock, stopped = iter(selected), threading.Lock(), threading.Event()
    rows, assigned = [], []
    def lane(index):
        while not stopped.is_set():
            with lock:
                remaining = deadline-clock()
                if remaining <= 0: return
                task = next(tasks, None)
                if task is None: return
                assigned.append(dict(lane=index, task_number=task['number'], instance_id=task['instance_id']))
            row = dict(worker(task, min(remaining, config['task_minutes']*60)))
            finished = clock()
            row.update(task_number=task['number'], instance_id=task['instance_id'], lane=index,
                completed_within_budget=row.get('status') == 'complete' and finished <= deadline,
                benchmark_elapsed_seconds=finished-start)
            row['resolved_within_budget'] = row['completed_within_budget'] and bool(row.get('verification', {}).get('resolved'))
            with lock:
                rows.append(row)
                with (directory/'progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, default=str)+'\n')
            if row.get('stopped_by_user'): stopped.set()
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(lane, i) for i in range(6)]
            for future in futures: future.result()
    finally:
        end = min(deadline, clock())
        result = dict(promoted=False, harness='adk', agent_profile=config['agent_profile'], model=config['model'],
            eligible_tasks=len(selected), attempted=len(rows), completed=sum(r['completed_within_budget'] for r in rows),
            resolved=sum(r['resolved_within_budget'] for r in rows), interrupted=sum(r.get('status') == 'interrupted' for r in rows),
            errors=sum(r.get('status') == 'error' for r in rows), budget_minutes=15,
            measured_minutes=(end-start)/60, warmup_seconds=WARMUP,
            post_warmup_measured_seconds=max(0, end-start-WARMUP), budget_exhausted=end >= deadline,
            actor_lanes=6, assigned_tasks=assigned, campaign_start_monotonic=start,
            measured_start_monotonic=start+WARMUP, measured_end_monotonic=end,
            full_quality_qualified=False, sustained_50pct_qualified=False, valid_10minute_workload=False,
            ADK_actor_executed=bool(rows),
            scope='Native six-agent tool loops,300s uninterrupted warmup then600s wall window. '
                  'Legacy measured_minutes includes warmup for the unchanged observer; post_warmup_measured_seconds is explicit. '
                  'Original task inputs, sampling, long output/thinking caps, compaction, tools and graders stay. '
                  'No replay padding, forced output or task repetition. Early exhaustion remains incomplete. '
                  'Actual useful context, work bounds, all ten minute windows and quality require independent audit.')
        (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def configure(benchmark, spec, cache):
    NATIVE_CONFIGURE(benchmark, spec, cache)
    normalize = benchmark.normalize
    def configured(config, prepared=None):
        value = normalize(config, prepared)
        value['measurement_warmup_seconds'] = WARMUP
        return value
    benchmark.normalize = configured


def run(args, spec):
    before = native.campaign, native.pipeline.configure
    native.campaign, native.pipeline.configure = campaign, configure
    try:
        return run_with_quality_counter_budget(lambda: native.run(args, spec))
    finally:
        native.campaign, native.pipeline.configure = before


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    run(args, json.loads(args.spec.read_text()))
