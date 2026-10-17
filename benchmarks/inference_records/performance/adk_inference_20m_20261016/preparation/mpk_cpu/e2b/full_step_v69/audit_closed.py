"""Close the real model attempt, retaining failures and raw execution evidence."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
ART = Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016')
REC = ROOT / 'benchmarks/inference_records/performance/adk_inference_20m_20261016'
LABEL = 'adk-e2b-full-step-20261017-v69'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES', '') != '':
        raise ValueError('CPU-only audit')
    job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL
    receipt = load(job / 'receipt.json')
    assert receipt['finished_utc'] and type(receipt['exit_code']) is int
    spec_path = ART / 'e2b_full_step_candidate_v69/spec.json'
    assert sha(spec_path) == '006c3e22b59198abdf1cb92ae3442a83e53e192c9814286465b9b48f613b57e2'
    spec = load(spec_path)
    assert all(sha(path) == digest for path, digest in spec['source_sha256'].items())
    run = Path(spec['output'])
    generation = run / 'generation'
    report = dict(terminal_exit_code=receipt['exit_code'], timed_out=receipt['timed_out'],
        wall_seconds=receipt['wall_seconds'], native_serial_exact=False,
        registered_tensors_equal=False, native_cache_verified=False,
        actual_full_model_trace_verified=False, candidate_fresh_target_exact=False,
        full_quality=False, speed_qualified=False, final600s_pair=False)
    outputs = generation / 'outputs.jsonl'
    if outputs.exists():
        actual = [json.loads(line) for line in outputs.read_text().splitlines()]
        expected = [json.loads(line) for line in Path(spec['control_outputs']).read_text().splitlines()]
        rows = []
        for a, b in zip(actual, expected):
            assert all(a[key] == b[key] for key in ('call', 'dataset', 'index', 'actual_prompt_token_ids'))
            rows.append(dict(call=a['call'], index=a['index'], output_equal=all(a[key] == b[key]
                for key in ('token_ids', 'text', 'finish_reason', 'stop_reason'))))
        report['native_responses'] = rows
        report['native_serial_exact'] = len(rows) == 9 and all(row['output_equal'] for row in rows if row['call'] > 1)
    state_path = generation / 'state/state.json'
    if state_path.exists():
        keys = ('kind', 'name', 'dtype', 'shape', 'stride', 'bytes', 'sha256')
        records = lambda state: {row['name']: {key: row[key] for key in keys} for row in state['tensors']}
        state = load(state_path)
        report['registered_tensors_equal'] = len(state['tensors']) == 621 and records(state) == records(load(spec['raw_state']))
    cache_path = generation / 'integration/native_cache_checks.json'
    if cache_path.exists():
        cache = load(cache_path)
        report['native_cache_verified'] = set(cache) == set(map(str, range(15))) and all(
            row['finite'] and row['original_K_equal'] and row['original_V_equal'] for row in cache.values())
    comparison = generation / 'integration/first_step_logit_comparison.json'
    if comparison.exists():
        report['first_step_logit_comparison'] = load(comparison)
    for name in ('generation/failure.json', 'generation/integration/candidate/failure.json',
        'generation/integration/first_token_mismatch.json'):
        if (run / name).exists():
            report[name] = load(run / name)
    mpk = run / 'mpk'
    graph_path = mpk / 'task_graph_rank0.json'
    if graph_path.exists():
        helper_path = ROOT / 'benchmarks/training_perf/mpk_staging/e2b/closed_audit_v9/audit.py'
        module_spec = importlib.util.spec_from_file_location('independent_full_trace', helper_path)
        helper = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(helper)
        graph = load(graph_path)
        counts = helper.validate_graph(graph, full=True)
        report['actual_generated_task_counts'] = dict(counts)
        expected_graph = load(ART / 'e2b_model_gelu_CPU_v54/generated/full_e2b_task_graph.json')
        report['canonical_graph_matches_CPU'] = helper.canonical_graph(graph) == helper.canonical_graph(expected_graph)
        factory = load(spec['factory_spec'])
        names = {int(number): name for name, number in re.findall(r'\b(TASK_[A-Z0-9_]+)\s*=\s*(\d+)',
            Path(factory['task_registry_header_path']).read_text())}
        stems = list(mpk.glob('*.profiler.json'))
        if stems:
            assert len(stems) == 1
            stem = str(stems[0]).removesuffix('.profiler.json')
            try:
                report['trace'] = helper.audit_trace(stem, factory, counts, names)
                report['actual_full_model_trace_verified'] = report['trace']['passed']
            except Exception as error:
                report['trace_audit_failure'] = str(error)
    completion = generation / 'integration/completion.json'
    if completion.exists():
        result = load(generation / 'integration/candidate/result.json')
        target = [json.loads(line) for line in outputs.read_text().splitlines()][-1]
        report['candidate_fresh_target_exact'] = load(completion)['passed'] and all(
            result[key] == target[key] for key in ('token_ids', 'finish_reason', 'stop_reason'))
    out = REC / 'e2b_full_step_v69'
    out.mkdir(exist_ok=False)
    records = []
    external = []
    copies = [(job / name, 'queue/' + name) for name in ('job.json', 'launch.json', 'receipt.json', 'log.txt')]
    copies += [(path, 'queue/sources/' + path.name) for path in (job / 'sources').iterdir() if path.is_file()]
    for directory, names, files in os.walk(run):
        names[:] = [name for name in names if name not in ('cache', 'ipc', 'tmp', '__pycache__')]
        for name in files:
            source = Path(directory) / name
            relative = str(source.relative_to(run))
            if source.suffix in ('.pt', '.so'):
                external.append(dict(path=str(source), sha256=sha(source), bytes=source.stat().st_size))
            elif source.suffix in ('.json', '.jsonl', '.csv', '.cu', '.bin', '.perfetto-trace', '.txt'):
                copies.append((source, relative))
    for source, name in copies:
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
        assert sha(source) == sha(target)
        records.append(dict(source_path=str(source), stored_path=name, sha256=sha(target), bytes=target.stat().st_size))
    report.update(retention_and_closed_audit_completed=True, retained_files=len(records),
        external_payloads=len(external), auditor_sha256=sha(__file__))
    for name, value in (('retention.json', dict(files=records, external_payloads=external)), ('closed_audit.json', report)):
        with (out / name).open('x') as stream:
            json.dump(value, stream, indent=2)
            stream.write('\n')
    print(json.dumps({key: report[key] for key in ('terminal_exit_code', 'native_serial_exact',
        'registered_tensors_equal', 'native_cache_verified', 'actual_full_model_trace_verified',
        'candidate_fresh_target_exact', 'retained_files', 'full_quality', 'speed_qualified')}))


if __name__ == '__main__':
    main()
