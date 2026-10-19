"""Locate genuine long actor calls without inventing exact native replay inputs."""
import bisect
from collections import Counter
import hashlib
import json
from pathlib import Path
import resource
import signal

ROOT = Path(__file__).resolve().parents[5]
BASE = Path(__file__).resolve().parents[1]
PREP = BASE/'preparation/long_context_catalog_v502_cache'
CONTROL = BASE/'preparation/native_P16384_nsys5_fd_v546'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def rows(manifest_path, manifest, name):
    meta = manifest['files'][name]
    if meta['stored_paths'] != [name]:
        raise ValueError('This bounded catalog requires original unsplit JSONL files')
    path = manifest_path.parent/name
    raw = path.read_bytes()
    assert len(raw) == meta['bytes'] and hashlib.sha256(raw).hexdigest() == meta['sha256']
    return [json.loads(line) for line in raw.splitlines()]


if __name__ == '__main__':
    signal.alarm(60)
    resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20))
    closed = json.loads((CONTROL/'closed_diagnostic_v546.json').read_text())
    assert closed['original_whole_window_work_valid']
    assert not closed['full_campaign_context_failures'] and not closed['metrics']['campaign_task_errors']
    run = Path(closed['run'])
    window_path = run/'performance/window.json'
    window = json.loads(window_path.read_text())
    begin,end = window['start_monotonic'],window['end_monotonic']
    task_ids_path = ROOT/'benchmarks/task_ids.json'
    task_ids = json.loads(task_ids_path.read_text())
    seen, selected = set(), {}
    for snapshot in closed['episode_evidence_index']['snapshots']:
        path = ROOT/snapshot['manifest']
        manifest = json.loads(path.read_text())
        assert manifest['snapshot_sha256'] == snapshot['snapshot_sha256']
        meta = manifest['files'].get('provider_calls.jsonl')
        if not meta or meta['sha256'] in seen:
            continue
        seen.add(meta['sha256'])
        provider = rows(path,manifest,'provider_calls.jsonl')
        starts = {row['call_id']:row for row in provider if row['type']=='start'}
        long = [row for row in provider if row['type']=='finish'
            and row['call_id'] in starts and isinstance(row.get('usage'),dict)
            and (row['usage']['prompt_tokens'] >= 30000 or row['usage']['total_tokens'] >= 31000)]
        if not long:
            continue
        calls = rows(path,manifest,'llm_requests.jsonl')
        requests = [row for row in calls if row['type']=='request']
        ids = [row['call_id'] for row in requests]
        assert ids == sorted(ids) and len(ids) == len(set(ids))
        for finish in long:
            start = starts[finish['call_id']]
            usage = finish['usage']
            assert start['prompt_tokens'] == usage['prompt_tokens']
            assert usage['prompt_tokens']+usage['completion_tokens'] == usage['total_tokens'] <= 32768
            index = bisect.bisect_right(ids,start['call_id'])-1
            assert index >= 0
            request = requests[index]
            following = ids[index+1] if index+1 < len(ids) else float('inf')
            inner = [row for row in starts.values() if request['call_id'] < row['call_id'] < following]
            responses = [row for row in calls if row['type']=='response' and row['call_id']==request['call_id']]
            started,finished = start['model_started_ns']/1e9,finish['finished_ns']/1e9
            assert finished >= started
            instance = manifest['instance_id']
            assert manifest['task_number'] == task_ids.index(instance)+1
            selected[start['call_id']] = dict(instance_id=instance,task_number=manifest['task_number'],
                provider_call_id=start['call_id'],outer_request_call_id=request['call_id'],
                original_call_kind=start.get('call_kind'),usage=usage,
                prompt_prefill_at_least_30K=usage['prompt_tokens']>=30000,
                reached_31K_combined=usage['total_tokens']>=31000,
                raw_token_trace_valid=finish.get('token_trace_valid'),
                raw_prompt_token_ids_retained=isinstance(finish.get('prompt_token_ids'),list),
                raw_output_token_ids_retained=isinstance(finish.get('output_token_ids'),list),
                model_interval_seconds_after_measurement_start=[started-begin,finished-begin],
                overlaps_measured_interval=started<end and finished>begin,
                fully_contained_in_measured_interval=begin<=started and finished<=end,
                outer_interval_provider_calls=len(inner),outer_response_rows=len(responses),
                outer_adapter_finish_reasons=[row['response'].get('finish_reason') for row in responses],
                request_SHA256=hashlib.sha256(json.dumps(request['request'],sort_keys=True).encode()).hexdigest(),
                source_manifest=str(path.relative_to(ROOT)),source_manifest_sha256=sha(path),
                provider_file_sha256=meta['sha256'],llm_requests_sha256=manifest['files']['llm_requests.jsonl']['sha256'],
                original_parameters=start['parameters'])
    report = dict(passed=True,unique_provider_files_checked=len(seen),selected_calls=len(selected),
        per_kind=dict(Counter(row['original_call_kind'] for row in selected.values())),
        selected=list(selected.values()),source_sha256={str(path):sha(path) for path in
            (Path(__file__),CONTROL/'closed_diagnostic_v546.json',window_path,task_ids_path,
             ROOT/'benchmarks/official_adk/runtime.py')},
        scope='Original retained actor/summary identity and tokenizer/usage counts, not a quality '
              'or uniform32K performance cohort. Outer and provider IDs are independently generated '
              'wall-clock IDs: an interval match is only a candidate join. Adapter finish labels '
              'are not an independent native stop witness. Missing raw generated token IDs prevent '
              'exact reconstruction of an original late-generation native KV state. Replaying a '
              'logged outer request requires the frozen adapter conversion and tokenizer checks. '
              'No messages, weights, actor policy or GPU job changed; no grading or reference data extracted.')
    PREP.mkdir(exist_ok=False)
    with (PREP/'catalog.json').open('x') as stream:
        stream.write(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(passed=True,calls=len(selected),kinds=report['per_kind'],
        intervals=[dict(task_number=row['task_number'],seconds=row['model_interval_seconds_after_measurement_start'],
            overlaps_measurement=row['overlaps_measured_interval']) for row in selected.values()]),indent=2))
