"""Recover only the completed native quality endpoint behind one RSS failure.

The failed queue/controller receipts remain unchanged and are never called a
successful launch. Every original model/data/training/quality gate is retained.
"""
import inspect
import json
from pathlib import Path
import re

import large_sft_quality_pair as original

LABEL = 'sft15-native-pilot3-quality-v3'
RSS_LINE = '    rss += next(int(line.split()[1]) * 1024 for line in path.read_text().splitlines() if line.startswith("VmRSS:"))'


def audit(directory):
    job = Path(directory).resolve()
    original.require(job.name == LABEL, 'Only the explicitly recognized native control is recoverable')
    output = job / 'worker'
    evidence = {}
    def read(path):
        original.require(path.is_file() and path.stat().st_size <= 32 * 2**20, 'Missing recovery metadata')
        evidence[str(path)] = original.sha(path)
        return json.loads(path.read_text())
    receipt = read(job / 'receipt.json')
    summary = read(output / 'summary.json')
    manifest = read(job / 'job.json')
    original.require(receipt['label'] == LABEL and receipt['exit_code'] == 1 and receipt['reason'] == 'completed'
                     and receipt['timed_out'] is False and receipt['gpus'] == list(range(6)),
                     'Exact closed non-timeout queue failure required')
    original.require(summary['passed'] is False and summary['error'] == 'StopIteration: '
                     and summary['energy_capture_error'] is None and summary['attention'] == 'native'
                     and summary['mode'] == 'pilot' and summary['collector_exit_codes'] == {}
                     and summary['exit_codes'] == [-9], 'Exact post-work RSS controller failure required')
    log = job / 'log.txt'
    text = log.read_text()
    evidence[str(log)] = original.sha(log)
    original.require(text.count('Traceback (most recent call last):') == 1
                     and text.rstrip().endswith('StopIteration')
                     and 'line 266, in controller' in text and RSS_LINE in text
                     and 'Timed out' not in text and 'MemoryError' not in text,
                     'Exact original RSS StopIteration traceback required')
    runner_pins = [(p,d) for p,d in manifest['source_sha256'].items() if Path(p).name == 'large_sft_run.py']
    original.require(len(runner_pins) == 1, 'One archived original controller required')
    archived = job / 'sources' / runner_pins[0][1]
    original.require(original.sha(archived) == runner_pins[0][1]
                     and archived.read_text().splitlines()[265].strip() == RSS_LINE.strip(),
                     'Failure line must match original pinned controller bytes')
    evidence[str(archived)] = original.sha(archived)
    original.require(not list(output.glob('rank*.error*')), 'Rank failure artifacts prohibit recovery')
    trace = output / 'torchrun.log'
    trace_text = trace.read_text()
    evidence[str(trace)] = original.sha(trace)
    original.require('Traceback (most recent call last):' not in trace_text, 'Rank traceback prohibits recovery')
    summary_time, error_time = (output / 'summary.json').stat().st_mtime_ns, log.stat().st_mtime_ns
    ranks = []
    for rank in range(6):
        path = output / f'rank{rank}.result.json'
        result = read(path)
        boot = read(output / f'rank{rank}.boot.json')
        original.require(result['rank'] == rank and result['cleanup_complete'] is True
                         and result['optimizer_steps'] == 3 and result['all220_LoRA_gradients'] is True
                         and len(result['rows']) == 4 and result['raw_gathers'] == 480
                         and 0 < result['elapsed_seconds'] <= summary['seconds'] <= receipt['wall_seconds']
                         and path.stat().st_mtime_ns < summary_time <= error_time,
                         'All six completed rank endpoints must precede controller failure closure')
        prefix = rf'kd:{boot["pid"]}:{boot["pid"]} \[{rank}\] NCCL INFO '
        original.require(len(re.findall(prefix + r'comm .* rank ' + str(rank) + r' nranks 6 .* - Destroy COMPLETE', trace_text)) >= 2
                         and re.search(prefix + r'ENV/Plugin: Closing env plugin ncclEnvDefault', trace_text),
                         'Both NCCL communicators and rank environment must close')
        ranks.append(dict(rank=rank, elapsed_seconds=result['elapsed_seconds'], result_mtime_ns=path.stat().st_mtime_ns))
    quality = read(output / 'quality.json')
    original.require((output / 'quality.json').stat().st_mtime_ns < summary_time
                     and all(r['training_state_preserved'] is True for r in quality['per_rank'])
                     and len(quality['per_rank']) == 6, 'Completed preserved-state held-out endpoint required')
    original.require(summary['peak_trainer_rss_bytes'] <= manifest['max_ram_gib'] * 2**30,
                     'RAM resource violation prohibits recovery')
    return dict(validated=True, measured_updates=3, controller_exit_success=False,
                trailing_failure_recovered=True, original_queue_exit_code=1, original_error=summary['error'],
                endpoint_scope='Only completed three-update common-native quality endpoint reusable; queue/controller launch remains failed',
                ranks=ranks, evidence_sha256=evidence)


def load_native(directory):
    recovery = audit(directory)
    source = inspect.getsource(original.load_job)
    seams = (
        ('receipt.get("exit_code") == 0', '_recovery["validated"] and receipt.get("exit_code") == 1'),
        ('summary["passed"] is True', '_recovery["validated"] and summary["passed"] is False'),
        ('summary["updates"] == 3', '_recovery["measured_updates"] == 3'),
    )
    for before, after in seams:
        original.require(source.count(before) == 1, 'Exact original closed-reader recovery seam')
        source = source.replace(before, after, 1)
    scope = {**original.__dict__, '_recovery': recovery}
    exec(compile(source, str(__file__) + ':original_endpoint_checks', 'exec'), scope)
    result = scope['load_job'](directory, 'native')
    original.require(len(result['query600']) == 6 and all(row['operation_records_complete']
                     and row['capture_complete600'] for row in result['query600']),
                     'Complete observations on all six ranks required for this recovery')
    result['control_recovery'] = recovery
    result['evidence_sha256'].update(recovery['evidence_sha256'])
    return result
