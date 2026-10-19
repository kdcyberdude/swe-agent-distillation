"""Bounded native ADK tool-loop screen after a closed singleton pipeline gate."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import threading
import time

import inference_adk_31b_natural_pipeline as pipeline
import inference_adk_campaign_10m as observed_native
from inference_adk_31b_cast_quality import first_samples
from inference_adk_power_tail import wait_for_board_tail
from inference_adk_request_screen import sha
from inference_adk_request_screen import post
from telemetry import Sampler


def campaign(selected, config, directory, worker, *, clock=time.monotonic):
    start = clock(); deadline = start+120; lock = threading.Lock(); tasks = iter(selected)
    rows = []; assigned = []; stopped = threading.Event()
    def lane(index):
        while not stopped.is_set():
            with lock:
                remaining = deadline-clock()
                if remaining <= 0:
                    return
                task = next(tasks, None)
                if task is None:
                    return
                assigned.append(dict(lane=index, task_number=task['number'], instance_id=task['instance_id']))
            row = worker(task, min(remaining, config['task_minutes']*60))
            finished = clock(); row = dict(row)
            row.update(task_number=task['number'], instance_id=task['instance_id'], lane=index,
                completed_within_budget=row.get('status') == 'complete' and finished <= deadline,
                benchmark_elapsed_seconds=finished-start)
            row['resolved_within_budget'] = row['completed_within_budget'] and bool(row.get('verification', {}).get('resolved'))
            with lock:
                rows.append(row)
                with (directory/'progress.jsonl').open('a') as stream:
                    stream.write(json.dumps(row, default=str)+'\n')
            if row.get('stopped_by_user'):
                stopped.set()
    try:
        with ThreadPoolExecutor(max_workers=6) as pool:
            futures = [pool.submit(lane, i) for i in range(6)]
            for future in futures:
                future.result()
    finally:
        elapsed = clock()-start
        result = dict(promoted=False, harness='adk', agent_profile=config['agent_profile'],
            model=config['model'], eligible_tasks=len(selected), attempted=len(rows),
            completed=sum(r['completed_within_budget'] for r in rows),
            resolved=sum(r['resolved_within_budget'] for r in rows),
            interrupted=sum(r.get('status') == 'interrupted' for r in rows),
            errors=sum(r.get('status') == 'error' for r in rows), budget_minutes=2,
            measured_minutes=min(elapsed, 120)/60, budget_exhausted=clock() >= deadline,
            actor_lanes=6, assigned_tasks=assigned, measured_start_monotonic=start,
            measured_end_monotonic=min(start+120, start+elapsed),
            full_quality_qualified=False, sustained_50pct_qualified=False, valid_10minute_workload=False,
            ADK_actor_executed=bool(rows),
            scope='120s native six-lane tool-loop diagnostic. Original selected task inputs, actor sampling, '
                  '16K maximum output and thinking budget, compaction, tools and official grader unchanged. '
                  'Queue admission overlaps independent tasks; no generated patch becomes another input. '
                  'Task setup/tools/grading/waits included. Original600s performance and full task/functional '
                  'quality obligations remain incomplete; short task outcomes are not a no-loss quality proof.')
        (directory/'summary.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


def run(args, spec):
    from gpu_queue import UUIDS
    if os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') != UUIDS:
        raise ValueError('Require the exclusive canonical six-GPU lease')
    proof = Path(spec['natural_pipeline_audit'])
    if sha(proof) != spec['natural_pipeline_audit_sha256']:
        raise ValueError('Closed natural-history evidence changed')
    audit = json.loads(proof.read_text())
    if (not audit['independent_frozen_natural_history_evidence_passed'] or audit['original_run_qualified'] or
            audit['original_exit_code'] != 1 or audit['conservative_gain'] <= 1.1 or
            not audit['natural_reply_at_least512_tokens_observed']):
        raise ValueError('Require a closed unchanged-response natural long-reply gain first')
    for name, digest in audit['source_sha256'].items():
        if sha(Path(name)) != digest:
            raise ValueError('Natural-history proof source changed')
    cache = pipeline.policy.base.contract(spec)
    module = Path(spec['isolated_budget_module'])
    if sha(module) != spec['isolated_budget_module_sha256']:
        raise ValueError('Singleton pipeline module changed')
    def setup(benchmark):
        pipeline.configure(benchmark, spec, cache)
        docker = benchmark.docker_command
        def mounted(config, prepared, directory, name):
            command = docker(config, prepared, directory, name)
            (directory/'request_pipeline_mode.json').write_text(json.dumps(dict(
                phase='native_ADK6', isolated=True, token_budget=1024)))
            return command
        benchmark.docker_command = mounted
        def observed(selected, config, directory, worker, *, clock):
            folder = directory/'native_parallel'; folder.mkdir()
            owners = pipeline.pipeline.b1.actual_workers(spec['serving_gpu_uuids'])
            (folder/'actual_workers.json').write_text(json.dumps(owners, indent=2)+'\n')
            def witness(name):
                reply = post(config['port'], 'collective_rpc', dict(method='gemma31b_partition_witness', timeout=30))
                (folder/(name+'.json')).write_text(json.dumps(reply, indent=2)+'\n')
                pipeline.policy.verify_policy(reply['results'])
                pipeline.partition.verify_placement(reply['results'], spec['pp_layer_partition'])
            witness('before')
            result = campaign(selected, config, directory, worker, clock=clock)
            witness('after')
            return result
        benchmark.campaign = observed
    path = args.output.parent/'whole_job_boards.csv'; sampler = Sampler(path, UUIDS); start = None
    try:
        first_samples(path, UUIDS); start = time.monotonic()
        observed_native.run(args, spec, configure=setup)
    finally:
        end = time.monotonic()
        try:
            tail = wait_for_board_tail(path, end, UUIDS)
        except Exception as error:
            tail = dict(failed=True, error=str(error))
        sampler.close()
        (args.output.parent/'whole_job_window.json').write_text(json.dumps(dict(
            start_monotonic=start, end_monotonic=end, board_tail=tail), indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--spec', required=True, type=Path); parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args(); run(args, json.loads(args.spec.read_text()))
