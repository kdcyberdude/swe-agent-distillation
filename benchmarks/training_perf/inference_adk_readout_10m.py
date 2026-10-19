"""Closed ADK campaign readout: actual counters, accepted work and explicit bounds."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sqlite3
import statistics

from inference_adk_flops import coefficients, request_flops


BF16_FP32_ACCUM_TFLOPS = (209.5, 209.5, 165.2, 165.2, 165.2, 209.5)
FP8_FP32_ACCUM_TFLOPS = (419., 419., 330.3, 330.3, 330.3, 419.)
FP32_SHADER_TFLOPS = (104.8, 104.8, 82.6, 82.6, 82.6, 104.8)
PEAK_SOURCE = 'https://images.nvidia.com/aem-dam/Solutions/geforce/blackwell/nvidia-rtx-blackwell-gpu-architecture.pdf'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def weighted(samples, begin, end, max_gap=None):
    """Integrate the recorded sample over its preceding interval; never fill gaps."""
    area = covered = 0.
    gap_max = 0
    for (a, _), (b, value) in zip(samples, samples[1:]):
        left, right = max(a, begin), min(b, end)
        if right <= left:
            continue
        gap_max = max(gap_max, b - a)
        if not math.isfinite(value) or (max_gap is not None and b - a > max_gap):
            continue
        area += (right - left) * value
        covered += right - left
    return dict(mean=area / covered if covered else None, coverage_fraction=covered / (end - begin),
                max_sample_gap_seconds=gap_max, integral=area)


def hardware(directory, begin, end, uuids):
    result = {}
    names = ('DRAM Read Bandwidth [Throughput %]', 'DRAM Write Bandwidth [Throughput %]',
             'PCIe RX Throughput [Throughput %]', 'PCIe TX Throughput [Throughput %]')
    for path in sorted(directory.glob('*.sqlite')):
        connection = sqlite3.connect(f'file:{path}?mode=ro', uri=True)
        origin = connection.execute('SELECT systemClockNs FROM TARGET_INFO_SESSION_START_TIME').fetchone()[0] / 1e9
        metadata = {i:dict(uuid='GPU-' + uuid.removeprefix('GPU-'), memory_bandwidth_B_s=bw)
                    for i,uuid,bw in connection.execute('SELECT id,uuid,memoryBandwidth FROM TARGET_INFO_GPU WHERE id<6')}
        mapping = {(t,m):n for t,m,n in connection.execute(
            'SELECT typeId,metricId,metricName FROM TARGET_INFO_GPU_METRICS') if n in names}
        ids = sorted({m for t,m in mapping})
        series = {key:[] for key in mapping}
        query = 'SELECT typeId,metricId,timestamp,value FROM GPU_METRICS WHERE metricId IN ('
        query += ','.join('?' for _ in ids) + ') AND timestamp BETWEEN ? AND ? ORDER BY timestamp'
        for t,m,ns,v in connection.execute(query, ids + [int((begin-origin-.2)*1e9), int((end-origin+.2)*1e9)]):
            if (t,m) in series:
                series[t,m].append((origin + ns / 1e9, v))
        for (t,m), samples in series.items():
            gpu = t & 255
            if not 0 <= gpu < 6 or metadata[gpu]['uuid'] != uuids[gpu]:
                raise ValueError('Hardware counter GPU/UUID is outside the measured allocation')
            value = weighted(samples, begin, end, max_gap=.2)
            if names.index(mapping[t,m]) < 2 and value['mean'] is not None:
                value['mean_GB_s'] = value['mean'] / 100 * metadata[gpu]['memory_bandwidth_B_s'] / 1e9
            result.setdefault(str(gpu), metadata[gpu] | dict(metrics={}))["metrics"][mapping[t,m]] = value
        connection.close()
    coverage = (len(result) == 6 and all(set(row['metrics']) == set(names) and
        all(v['coverage_fraction'] >= .995 for v in row['metrics'].values()) for row in result.values()))
    return dict(all_six_DRAM_PCIe_coverage_passed=coverage, per_gpu=result,
        scope='100Hz hardware throughput counters, time weighted over the actual interval; DRAM GB/s derives from device memoryBandwidth. PCIe counter percentages and independent NVML KB/s retain their native units.')


def boards(path, begin, end, uuids):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    result = {}
    for gpu, uuid in enumerate(uuids):
        selected = [r for r in rows if r['uuid'] == uuid]
        power = weighted([(float(r['monotonic_seconds']),float(r['board_power_watts'])) for r in selected], begin, end)
        inside = [r for r in selected if begin <= float(r['monotonic_seconds']) <= end and r['energy_millijoules']]
        counter = None
        if len(inside) > 1:
            energies = [int(r['energy_millijoules']) for r in inside]
            if any(a > b for a,b in zip(energies, energies[1:])):
                raise ValueError('Cumulative board energy counter reset')
            counter = dict(joules=(energies[-1]-energies[0])/1000,
                first_query_monotonic=float(inside[0]['monotonic_seconds']),
                last_query_monotonic=float(inside[-1]['monotonic_seconds']),
                scope='Observed interior cumulative counter difference; query timestamps precede the NVML read. Boundary gaps are not extrapolated.')
        pcie = {key:weighted([(float(r['monotonic_seconds']),float(r[key])) for r in selected if r[key]], begin, end)
                for key in ('pcie_rx_nvml_kb_s','pcie_tx_nvml_kb_s')}
        result[str(gpu)] = dict(uuid=uuid, board_power_watts=power, cumulative_energy=counter, pcie=pcie)
    return dict(per_gpu=result, observed_power_integral_joules=sum(r['board_power_watts']['integral'] for r in result.values()),
        sum_mean_board_watts=sum(r['board_power_watts']['mean'] for r in result.values()),
        min_power_coverage=min(r['board_power_watts']['coverage_fraction'] for r in result.values()),
        scope='Six boards only, excludes host power. Power integral uses observed coverage; do not call missing boundary coverage exact full-window energy.')


def metric(rows, name):
    return sum(v for k,v in rows.items() if k == 'vllm:'+name or k.startswith('vllm:'+name+'{'))


def precision_reference(ledger, work):
    """Precision-aware ideal arithmetic seconds, with GDN mapping bracketed."""
    parts = work['components']
    fp8 = work['queries'] * ledger['fp8_projections_per_query']
    bf16 = work['queries'] * ledger['bf16_projections_per_query'] + parts['attention'] + parts['output_head']
    other = parts['gdn_matrix'] + parts['gdn_convolution']
    core = fp8/(sum(FP8_FP32_ACCUM_TFLOPS)*1e12) + bf16/(sum(BF16_FP32_ACCUM_TFLOPS)*1e12)
    return dict(lower_seconds=core + other/(sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
                upper_seconds=core + other/(sum(FP32_SHADER_TFLOPS)*1e12),
                FP8_projection_FLOPs=fp8,BF16_matrix_FLOPs=bf16,GDN_FLOPs=other)


def analyze(job, user_stop=None):
    manifest, launch, receipt = (json.loads((job/name).read_text()) for name in ('job.json','launch.json','receipt.json'))
    if receipt.get('exit_code') is None or not receipt.get('finished_utc'):
        raise ValueError('Require a terminal queue receipt')
    if manifest['gpus'] != list(range(6)) or manifest['source_sha256'] != launch['source_sha256']:
        raise ValueError('Exclusive six-GPU source/launch join failed')
    for name,digest in manifest['source_sha256'].items():
        if sha(job/'sources'/digest) != digest:
            raise ValueError('Archived source bytes changed: ' + name)
    directory = Path(json.loads((job/'worker/campaign_location.json').read_text())['directory'])
    summary, config = (json.loads((directory/name).read_text()) for name in ('summary.json','config.json'))
    window = json.loads((directory/'performance/window.json').read_text())
    begin = window['start_monotonic']; end = begin + 600.
    observed_seconds = window['end_monotonic'] - begin
    ordinary = (summary['budget_minutes'] in (10,20) and summary['budget_exhausted'] and
        summary['measured_minutes'] == summary['budget_minutes'] and observed_seconds >= 600.)
    stop = json.loads(user_stop.read_text()) if user_stop else None
    authorized_stop = bool(stop and stop['run'] == str(directory) and stop['pid'] == window['pid'] and
        stop['signal'] == 'SIGINT' and stop['actual_signal_monotonic'] >= end and observed_seconds >= 600.)
    if not ordinary and not authorized_stop:
        raise ValueError('Require a complete600second window or the explicit user-authorized10minute stop')
    progress = [json.loads(line) for line in (directory/'progress.jsonl').read_text().splitlines()]
    attempted = [row for row in progress if row['benchmark_elapsed_seconds'] - row['elapsed_seconds'] < 600.]
    completed_rows = [row for row in attempted if row['status']=='complete' and row['benchmark_elapsed_seconds']<=600.]
    measurement_summary = dict(model=summary['model'],budget_minutes=10,measured_minutes=10.,
        attempted=len(attempted),completed=len(completed_rows),
        resolved=sum(bool(row.get('verification',{}).get('resolved')) for row in completed_rows),
        interrupted=sum(row['benchmark_elapsed_seconds']>600. or row['status']=='interrupted' for row in attempted),
        errors=sum(row['status']=='error' and row['benchmark_elapsed_seconds']<=600. for row in attempted),
        source_budget_minutes=summary['budget_minutes'],
        scope='Exact first600seconds. Task completions/grading after the cutoff are excluded; original source summary is retained separately.')
    ledger = coefficients(json.loads((Path(config['model_dir'])/'config.json').read_text()))
    starts, finishes, errors = {}, {}, []
    evidence = [job/'job.json',job/'launch.json',job/'receipt.json',directory/'summary.json',
                directory/'config.json',directory/'server_config.json',directory/'performance/window.json',
                directory/'performance/collector_exit.json',directory/'performance/boards.csv',
                Path(config['model_dir'])/'config.json']
    if user_stop:evidence.append(user_stop)
    evidence.extend(sorted((directory/'performance').glob('*.sqlite')))
    for path in sorted((directory/'episodes').glob('*/provider_calls.jsonl')):
        evidence.append(path)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['type'] == 'start':
                starts[row['call_id']] = row
            elif row['type'] == 'finish':
                finishes[row['call_id']] = row
            else:
                errors.append(row)
    lower = upper = prompts = computed = generated = completed = 0
    precision_lower = precision_upper = 0.
    lengths, partial, work_records = [], [], []
    for call_id, call in starts.items():
        start = call['model_started_ns'] / 1e9
        finish = finishes.get(call_id)
        stop = finish['finished_ns'] / 1e9 if finish else math.inf
        if start >= end or stop <= begin:
            continue
        lengths.append(call['prompt_tokens'])
        if finish and start >= begin and stop <= end:
            usage = finish['usage']
            if usage['prompt_tokens'] != call['prompt_tokens']:
                raise ValueError('Tokenizer and actual provider prompt counts differ')
            cached = usage['prompt_tokens_details']['cached_tokens']
            work = request_flops(ledger, usage['prompt_tokens'], cached, usage['completion_tokens'])
            lower += work['total']
            upper += work['total']
            precision = precision_reference(ledger, work)
            precision_lower += precision['lower_seconds']
            precision_upper += precision['upper_seconds']
            prompts += usage['prompt_tokens']
            computed += usage['prompt_tokens'] - cached
            generated += usage['completion_tokens']
            completed += 1
            work_records.append(dict(call_id=call_id,start=start,stop=stop,work=work))
        else:
            # Conservative: the complete uncached request allowance bounds any
            # unobserved work. Never distribute a whole request uniformly in time.
            allowed = call['parameters'].get('max_completion_tokens',call['parameters'].get('max_tokens',16384))
            maximum = request_flops(ledger, call['prompt_tokens'], 0, allowed)
            upper += maximum['total']
            precision_upper += precision_reference(ledger, maximum)['upper_seconds']
            partial.append(dict(call_id=call_id,prompt_tokens=call['prompt_tokens'],upper_FLOPs=maximum['total']))
    raw_before = raw_after = first = None
    sample_path = directory/'performance/server_metrics.jsonl'
    evidence.append(sample_path)
    for line in sample_path.open():
        row = json.loads(line)
        if 'metrics' not in row:
            continue
        first = first or row
        if row['after']['monotonic_ns']/1e9 <= end:
            raw_before = row
        elif raw_after is None and row['before']['monotonic_ns']/1e9 >= end:
            raw_after = row
    observed = raw_before['metrics']
    def get(name): return metric(observed,name)-metric(first['metrics'],name)
    latency_count = get('request_prefill_time_seconds_count')
    joined = latency_count == completed
    prefill_time, decode_time = get('request_prefill_time_seconds_sum'), get('request_decode_time_seconds_sum')
    seconds = end - begin
    metrics = dict(completed_provider_calls=completed, completed_prompt_tokens=prompts,
        completed_computed_prompt_tokens=computed, completed_generated_tokens=generated,
        completed_output_tokens_per_full_wall_second=generated/seconds,
        completed_call_latency_counter_join=joined, server_completed_latency_count=latency_count,
        computed_prefill_tokens_per_prefill_second=computed/prefill_time if joined and prefill_time else None,
        logical_prefill_tokens_per_prefill_second=prompts/prefill_time if joined and prefill_time else None,
        generation_tokens_excluding_first_per_decode_second=(generated-completed)/decode_time if joined and decode_time else None,
        mean_TTFT_seconds=get('time_to_first_token_seconds_sum')/get('time_to_first_token_seconds_count') if get('time_to_first_token_seconds_count') else None,
        server_endpoint_before=raw_before, server_endpoint_after=raw_after)
    exits = json.loads((directory/'performance/collector_exit.json').read_text())
    non_deadline_errors = [r for r in errors if r.get('error') != 'CancelledError' or r['finished_ns']/1e9 < end-.1]
    valid = (receipt['exit_code'] == 0 and (ordinary or authorized_stop)
             and summary['errors'] == 0 and completed > 0 and not non_deadline_errors
             and all(c in (0,130) for c in exits.values()))
    qwen_audit = None
    if ledger['model_type'] == 'qwen3_5_text':
        audit_path = job/'worker/mtp_audit.json'
        identity_path = job/'model-preflight.json'
        qwen_audit = dict(mtp=json.loads(audit_path.read_text()),identity=json.loads(identity_path.read_text()))
        expected = dict(enable_thinking=True,reasoning_effort='xhigh',preserve_thinking=True)
        qwen_audit['every_provider_request_xhigh'] = all(
            row['parameters'].get('extra_body',{}).get('chat_template_kwargs') == expected and
            row['parameters']['extra_body'].get('reasoning_effort') == 'xhigh' and
            'thinking_token_budget' not in row['parameters']['extra_body'] for row in starts.values())
        valid = valid and qwen_audit['mtp']['passed'] and qwen_audit['identity']['verified'] and qwen_audit['every_provider_request_xhigh']
        evidence += [audit_path,identity_path]
    return dict(job=str(job), run=str(directory), valid_10minute_workload=valid,
        scope='Runtime completion, model quality, hardware coverage and numerical qualification remain separate. No Mirage improvement or promotion inferred.',
        summary=summary, measurement_summary=measurement_summary, source_observed_seconds=observed_seconds,
        source_window_kind='user_authorized_10minute_stop' if authorized_stop else 'first600seconds_of_completed_source',
        seconds=seconds, context=dict(configured=config['context_length'],
            compaction_threshold=config['compaction_tokens'], minimum=min(lengths),median=statistics.median(lengths),maximum=max(lengths)),
        model=config['model'], image_id=config['serving_image_id'], model_matrix_ledger=ledger,
        useful_matrix_MFU=dict(FLOPs_lower=lower,FLOPs_upper=upper,
            BF16_reference_pct_lower=100*lower/(seconds*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            BF16_reference_pct_upper=100*upper/(seconds*sum(BF16_FP32_ACCUM_TFLOPS)*1e12),
            peak_TFLOPs_per_gpu=BF16_FP32_ACCUM_TFLOPS,peak_source=PEAK_SOURCE,
            scope='Accepted-target matrix work only, excluding cached work and speculative overhead. Gemma dense BF16/FP32-accumulate reference; Qwen FP8 requires separate precision-normalized interpretation. Scalar ops excluded; partial requests bounded rather than silently omitted.',
            partial_requests=partial,completed_request_work=work_records),
        precision_normalized_reference=dict(pct_lower=100*precision_lower/seconds,pct_upper=100*precision_upper/seconds,
            FP8_FP32_accumulate_TFLOPs_per_gpu=FP8_FP32_ACCUM_TFLOPS,
            BF16_FP32_accumulate_TFLOPs_per_gpu=BF16_FP32_ACCUM_TFLOPS,
            FP32_shader_TFLOPs_per_gpu=FP32_SHADER_TFLOPS,peak_source=PEAK_SOURCE,
            scope='Useful accepted-target matrix arithmetic normalized by original precision: FP8 projections versus FP8/FP32-accumulate peak; ignored BA/head and attention matrices versus BF16/FP32 peak. GDN recurrence/convolution mapping is bracketed between BF16 tensor and FP32 shader reference rates; not inferred hardware utilization. Bounds also include incomplete requests. Draft/rejected work and scalar operations excluded.'),
        request_metrics=metrics,provider_errors=errors,qwen_audit=qwen_audit,
        hardware=hardware(directory/'performance',begin,end,launch['uuids']),
        power_energy=boards(directory/'performance/boards.csv',begin,end,launch['uuids']),
        evidence_sha256={str(p):sha(p) for p in evidence},readout_source_sha256=sha(Path(__file__)),
        analysis_source_sha256={str(p):sha(p) for p in (Path(__file__),Path(__file__).with_name('inference_adk_flops.py'))})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--user-stop-receipt',type=Path)
    args = parser.parse_args()
    result = analyze(args.job,args.user_stop_receipt)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(valid_10minute_workload=result['valid_10minute_workload'],
        summary=result['measurement_summary'],context=result['context'],
        MFU_lower=result['useful_matrix_MFU']['BF16_reference_pct_lower'],
        MFU_upper=result['useful_matrix_MFU']['BF16_reference_pct_upper'],
        precision_normalized_reference=result['precision_normalized_reference'],
        hardware_coverage=result['hardware']['all_six_DRAM_PCIe_coverage_passed'],
        mean_board_watts=result['power_energy']['sum_mean_board_watts'],output=str(args.output))))
