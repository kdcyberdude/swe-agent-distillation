def concurrent_campaign(selected, config, directory, worker, *, clock=time.monotonic):
    start = clock()
    deadline = start + config['minutes'] * 60
    # Each lane owns a sticky replica, including actor and compaction requests.
    groups = [[] for _ in range(6)]
    for task in selected:
        rank = int.from_bytes(hashlib.sha256(task['instance_id'].encode()).digest()[:4], 'little') % 6
        groups[rank].append(task)
    batches = config.get('selected_batches', [1] * 6)
    lanes = [tasks[slot::batch] for tasks, batch in zip(groups, batches, strict=True) for slot in range(batch)]
    if config.get('replicated_lanes'):
        if not config.get('refill_tasks'):
            raise ValueError('Replicated lanes require continuous independent task restarts')
        lanes = [[dict(task, episode_key=f"{task['instance_id']}--r{rank}-lane{slot}")
                  for task in tasks[slot % len(tasks):] + tasks[:slot % len(tasks)]]
                 for rank, (tasks, batch) in enumerate(zip(groups, batches, strict=True))
                 if tasks for slot in range(batch)]
    lanes = interleave_lanes(lanes)
    rows = []
    lock = threading.Lock()

    def lane(tasks):
        for task in itertools.cycle(tasks) if config.get('refill_tasks') else tasks:
            if deadline <= clock():
                break
            while deadline > clock():
                row = worker(task, min(deadline - clock(), config['task_minutes'] * 60))
                row['benchmark_elapsed_seconds'] = clock() - start
                row['completed_within_budget'] = row.get('status') == 'complete' and clock() <= deadline
                row['resolved_within_budget'] = row['completed_within_budget'] and bool(row.get('verification', {}).get('resolved'))
                episode = directory / 'episodes' / (task.get('episode_key') or task['instance_id'])
                monitor = episode / 'compaction_monitor.jsonl'
                failures = [json.loads(line) for line in monitor.read_text().splitlines()
                            if json.loads(line).get('type') == 'context_failure'] if monitor.exists() else []
                retry = row.get('status') == 'error' and failures and any(
                    item['next_threshold'] < item['attempted_threshold'] for item in failures)
                if retry or config.get('refill_tasks'):
                    # Restart from the original input; keep failed attempts intact.
                    archive = directory / 'prior_attempts' / (task.get('episode_key') or task['instance_id']) / str(time.time_ns())
                    archive.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(episode), archive)
                    episode = archive
                row['episode_directory'] = str(episode)
                with lock:
                    rows.append(row)
                    with (directory / 'progress.jsonl').open('a') as output:
                        output.write(json.dumps(row, default=str) + '\n')
                if not retry:
                    break
            if deadline <= clock() or row.get('stopped_by_user') or row.get('stop_campaign'):
                break

    try:
        with ThreadPoolExecutor(max_workers=sum(batches)) as pool:
            futures = [pool.submit(lane, tasks) for tasks in lanes if tasks]
            for future in as_completed(futures):
                future.result()
    finally:
        seconds = min(clock() - start, config['minutes'] * 60)
        completed = sum(row['completed_within_budget'] for row in rows)
        resolved = sum(row['resolved_within_budget'] for row in rows)
        summary = dict(harness='adk', agent_profile=config['agent_profile'], model=config['model'],
            eligible_tasks=len(selected), attempted=len(rows), completed=completed, resolved=resolved,
            interrupted=sum(row.get('status') == 'interrupted' for row in rows),
            errors=sum(row.get('status') == 'error' for row in rows),
            late_results=sum(row.get('status') == 'complete' and not row['completed_within_budget'] for row in rows),
            budget_minutes=config['minutes'], measured_minutes=seconds / 60,
            completed_per_minute=completed / (seconds / 60) if seconds else 0,
            resolved_per_minute=resolved / (seconds / 60) if seconds else 0,
            budget_exhausted=clock() >= deadline, concurrent_task_lanes=sum(batches), selected_batches=batches,
            competition_context_settings=config['competition_settings'], grader='official-swegemma-0.2.11',
            refill_tasks=config.get('refill_tasks', False),
            replicated_lanes=config.get('replicated_lanes', False),
            unique_tasks_attempted=len({row['instance_id'] for row in rows}),
            workload='continuous ADK task restarts' if config.get('refill_tasks') else 'finite ADK task cohort',
            timing='Fixed-batch concurrent official ADK task loops; model startup excluded; tools and grading included')
        write(directory / 'summary.json', summary)
    return summary
