def measurement(directory, config, *, window=None):
    if window is None:
        window = json.loads((directory / 'performance/window.json').read_text())
    begin, end = window['start_monotonic'], window['end_monotonic']
    ledger = coefficients(json.loads((Path(config['model_dir']) / 'config.json').read_text()))
    starts, finishes, errors = {}, {}, []
    for path in sorted(directory.rglob('provider_calls.jsonl')):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['type'] == 'start':
                starts[row['call_id']] = row
            elif row['type'] == 'finish':
                finishes[row['call_id']] = row
            else:
                errors.append(row)
    lower = upper = generated = completed = prefill_tokens = 0
    # Keep minute boundaries relative to the actual measurement clock.
    minute_windows = [dict(start=begin + i * 60, end=min(begin + (i + 1) * 60, end), lower=0, upper=0)
                      for i in range(int((end - begin + 59) // 60))]
    intervals, prompts = [], []
    for call_id, call in starts.items():
        left = call['model_started_ns'] / 1e9
        finish = finishes.get(call_id)
        right = finish['finished_ns'] / 1e9 if finish else end
        if left >= end or right <= begin:
            continue
        intervals.append((max(left, begin), min(right, end)))
        prompts.append(call['prompt_tokens'])
        if finish and left >= begin and right <= end:
            usage = finish['usage']
            if usage['prompt_tokens'] != call['prompt_tokens']:
                raise ValueError('Consumed usage and tokenized prompt differ')
            cached = usage['prompt_tokens_details']['cached_tokens']
            work = request_flops(ledger, call['prompt_tokens'], cached, usage['completion_tokens'])['total']
            lower += work
            upper += work
            generated += usage['completion_tokens']
            prefill_tokens += call['prompt_tokens'] - cached
            completed += 1
        else:
            parameters = call['parameters']
            cap = parameters.get('max_completion_tokens') or parameters.get('max_tokens') or 32768
            cap = min(cap, 32768 - call['prompt_tokens'])
            work = request_flops(ledger, call['prompt_tokens'], 0, cap)['total']
            upper += work
        for minute in minute_windows:
            if left >= minute['end'] or right <= minute['start']:
                continue
            minute['upper'] += work
            if finish and left >= minute['start'] and right <= minute['end']:
                minute['lower'] += work
    active = 0.
    previous = begin
    for left, right in sorted(intervals):
        active += max(0., right - max(left, previous))
        previous = max(previous, right)
    seconds = end - begin
    peak = sum(BF16_FP32_ACCUM_TFLOPS) * 1e12
    summary = json.loads((directory / 'summary.json').read_text())
    warmup = window.get('warmup_seconds', 0)
    task_errors = summary['errors']
    if warmup:
        origin = window['campaign_start_monotonic']
        task_errors = sum(row['status'] == 'error' and origin + row['benchmark_elapsed_seconds'] >= begin
                          for row in (json.loads(line) for line in (directory / 'progress.jsonl').read_text().splitlines()))
    result = dict(model=MODEL, seconds=seconds, completed_calls=completed,
        measurement_warmup_seconds=warmup, observed_task_errors=task_errors,
        context_ceiling=32768, compaction_tokens=config['compaction_tokens'],
        adaptive_compaction=config.get('adaptive_compaction', False),
        selected_batches=config.get('selected_batches'),
        actual_prompt_min=min(prompts) if prompts else None, actual_prompt_max=max(prompts) if prompts else None,
        completed_output_tokens_per_wall_second=generated / seconds,
        completed_uncached_prefill_tokens_per_wall_second=prefill_tokens / seconds,
        one_minute_MFU_bounds=[dict(start_seconds=row['start'] - begin,
            seconds=row['end'] - row['start'],
            lower_pct=100 * row['lower'] / ((row['end'] - row['start']) * peak),
            upper_pct=100 * row['upper'] / ((row['end'] - row['start']) * peak)) for row in minute_windows],
        useful_BF16_reference_MFU_pct_lower=100 * lower / (seconds * peak),
        useful_BF16_reference_MFU_pct_upper=100 * upper / (seconds * peak),
        provider_interval_union_seconds=active,
        useful_BF16_reference_MFU_during_provider_intervals_pct_lower=100 * lower / (active * peak) if active else None,
        useful_BF16_reference_MFU_during_provider_intervals_pct_upper=100 * upper / (active * peak) if active else None,
        hardware=hardware(directory / 'performance', begin, end, UUIDS),
        power_energy=boards(directory / 'performance/boards.csv', begin, end, UUIDS), provider_errors=errors,
        scope='Useful dense-equivalent matrix work divided by six-GPU BF16/FP32-accumulate peak; '
              'not INT4 hardware utilization. In-flight work is bounded. Provider intervals include serving waits.')
    result['campaign_error'] = window.get('campaign_error')
    result['valid_600second_window'] = (not result['campaign_error']
        and seconds == 600 and completed > 0 and task_errors == 0
        and result['hardware']['all_six_DRAM_PCIe_coverage_passed']
        and result['power_energy']['min_power_coverage'] >= .995
        and all(row['error'] in ('CancelledError', 'KeyboardInterrupt')
                and row['finished_ns'] / 1e9 >= end - .1 for row in errors if row['finished_ns'] / 1e9 >= begin))
    steps = step_work(directory, begin, end)
    if steps:
        steps['valid'] &= all(header['ledger'] == ledger
            and header.get('checkpoint_config_sha256') == sha(Path(config['model_dir']) / 'config.json')
            and header['source_sha256'] == config.get('step_observer_source_sha256') for header in steps['headers'])
        result['step_work'] = steps
        result['valid_600second_window'] &= steps['valid']
    if config.get('adaptive_compaction'):
        path = Path(config['compaction_state_dir']) / 'state.json'
        result['compaction_state_before'] = config['compaction_state_before']
        result['compaction_state_after'] = json.loads(path.read_text()) if path.exists() else None
        records = [json.loads(line) for path in directory.rglob('compaction_monitor.jsonl')
                   for line in path.read_text().splitlines()]
        if warmup:
            records = [row for row in records if begin <= row['monotonic_ns'] / 1e9 <= end]
        result['observed_completed_summaries'] = sum(row['type'] == 'summary_completed' for row in records)
        result['observed_context_failures'] = sum(row['type'] == 'context_failure' for row in records)
        result['summary_stability_observed'] = result['observed_completed_summaries'] > 0 and result['observed_context_failures'] == 0
    return result
