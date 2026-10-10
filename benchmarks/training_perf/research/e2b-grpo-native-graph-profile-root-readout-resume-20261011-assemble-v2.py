"""Root CPU-only review and one-pass native trace permit assembly."""
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import time

H = Path(__file__).resolve().parent
P = 'e2b-grpo-native-graph-profile-root-readout-resume-20261011-'
V = 'e2b-grpo-native-graph-profile-correlation-fix-resume-20261011-'
OLD = 'e2b-grpo-native-graph-profile-readout-next-resume-20261011-'


def main():
    start = time.perf_counter()
    assert os.sched_getaffinity(0) == {47}
    assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    read_bytes = 0

    def raw(path):
        nonlocal read_bytes
        assert path.resolve() == path and not path.is_symlink()
        assert 0 < path.stat().st_size <= 2**21
        assert read_bytes + path.stat().st_size <= 16*2**20
        value = path.read_bytes()
        read_bytes += len(value)
        return value

    def pin(path, value=None):
        value = raw(path) if value is None else value
        return dict(path=str(path), bytes=len(value), sha256=hashlib.sha256(value).hexdigest())

    def load(path):
        value = raw(path)
        ns = dict(__name__='_root_focused_review', __file__=str(path))
        exec(compile(value, str(path), 'exec'), ns)
        return ns, value

    def publish(name, value):
        path = H/(P+name)
        encoded = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()+b'\n'
        assert len(encoded) <= 2**20
        with path.open('xb') as f:
            f.write(encoded)
        path.chmod(0o444)
        return pin(path, encoded)

    reader_path = H/(V+'reader-v2.py')
    reader, reader_raw = load(reader_path)
    old, old_raw = load(H/(OLD+'reader-v1.py'))
    fixture, _ = load(H/(OLD+'source-proof-v1.py'))
    rendered = reader['_compose_source'](old_raw)
    inverse = rendered
    for before, after, count in reversed(reader['_SEAMS']):
        assert inverse.count(after) == count
        inverse = inverse.replace(after, before)
    assert inverse.encode() == old_raw
    functions = lambda source: {n.name: ast.dump(n, include_attributes=False)
        for n in ast.parse(source).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    before, after = functions(old_raw), functions(rendered)
    assert all(before[k] == after[k] for k in before if k not in ('decode', 'run', 'main'))
    trace = fixture['trace_fixture']()
    base = reader['decode'](trace)
    assert base['captured_device_sum_ns'] == 27000 and base['captured_device_union_ns'] == 20000
    cross = copy.deepcopy(trace)
    extra = copy.deepcopy(cross['traceEvents'][2]); extra['tid'] = 2
    cross['traceEvents'].append(extra)
    assert old['decode'](cross)['model_correlated_GPU_events'] == 3
    repaired = reader['decode'](cross)
    assert repaired['model_correlated_GPU_events'] == 2 and repaired['correlation_conflicts'] == 1
    duplicate = copy.deepcopy(trace)
    duplicate['traceEvents'].append(copy.deepcopy(duplicate['traceEvents'][0]))
    assert reader['decode'](duplicate)['model_correlated_GPU_events'] == 1
    nested = copy.deepcopy(trace)
    extra = copy.deepcopy(nested['traceEvents'][2]); extra.update(cat='cuda_driver', name='cuGraphLaunch', ts=1.25, dur=.5)
    nested['traceEvents'].append(extra)
    assert reader['decode'](nested)['model_correlated_GPU_events'] == 3
    authored = json.loads(raw(H/(V+'source-review-v2.json')))
    providers = dict(authored['reviewed_source_sha256'])
    assert providers[str(reader_path)] == hashlib.sha256(reader_raw).hexdigest()
    prep = json.loads(raw(Path(reader['PROFILE_PREP']['path'])))
    assert all(providers.get(p) == d for p, d in prep['source_sha256'].items())
    review = publish('independent-review-v2.json', dict(
        schema='root_native_graph_profile_correlation_review_v2', independent=True,
        source_review_passed=True, blockers=[], reviewed_source_sha256=providers,
        exact_whole_source_inverse=True, native_read_validators_unchanged=True,
        focused_controls=['cross_host_lane_unknown', 'duplicate_occurrence_unknown',
                          'nested_runtime_driver_same_occurrence', 'GPU_interval_totals_unchanged'],
        author_review=pin(H/(V+'source-review-v2.json')),
        raw_reads=0, GPU_calls=0, original_provider_reviews_reused=True))
    job = reader['JOB']
    runtime_path = job/'worker/profile-runtime.json'
    runtime_raw = raw(runtime_path); runtime = json.loads(runtime_raw)
    actor_path = Path(runtime['actor_plan']['path'])
    actor_raw = raw(actor_path); actor = json.loads(actor_raw)
    result_path = Path(runtime['native_result']['path'])
    result_raw = raw(result_path); result = json.loads(result_raw)
    paths = dict(job=job/'job.json', launch=job/'launch.json', receipt=job/'receipt.json',
        profile_runtime=runtime_path, actor_plan=actor_path,
        native_plan=Path(runtime['native_arm_plan']['path']), native_result=result_path,
        http=job/'worker/native/original.http.json', tokenized=job/'worker/native/tokenize.json',
        sampler=job/'worker/native/original.sampler.json', terminal=Path(result['arms'][0]['terminal_path']),
        head=job/'worker/native/realized-head.json', profile_start=job/'worker/native/profile-start.json',
        profile_stop=job/'worker/native/profile-stop.json', original_packet=Path(actor['original_eight_request_packet']['path']),
        retained_request=Path(actor['retained_HTTP_request']['path']))
    retained = {str(runtime_path): runtime_raw, str(actor_path): actor_raw, str(result_path): result_raw}
    metadata = {k: pin(p, retained.get(str(p))) for k, p in paths.items()}
    assert set(metadata) == set(reader['META'])
    cost_path = H/(P+'cost-v1.json'); cost_raw = raw(cost_path); cost = json.loads(cost_raw)
    assert cost['limits'] == reader['LIMITS'] and cost['root_authorized'] is True
    inventory = runtime['trace_inventory']
    trace_path = Path(inventory['path']); st = trace_path.stat()
    assert trace_path.resolve() == trace_path and not trace_path.is_symlink()
    assert [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns] == inventory['stat']
    assert st.st_size == inventory['bytes'] <= reader['LIMITS']['raw_bytes']
    permit = publish('permit-v2.json', dict(
        schema='e2b_native_graph_profile_reader_root_permit_v1', root_authorized_once=True,
        limits=reader['LIMITS'], reader=pin(reader_path, reader_raw), independent_review=review,
        root_cost=pin(cost_path, cost_raw), job=str(job), output=str(H/(V+'actual-report-v2.json')),
        metadata=metadata, trace=dict(path=str(trace_path), bytes=st.st_size, stat=inventory['stat'], sha256=None)))
    receipt = publish('assembly-result-v2.json', dict(passed=True, permit=permit,
        independent_review=review, source_and_metadata_read_bytes=read_bytes,
        raw_trace_opens=0, GPU_calls=0, CPU47_wall_seconds=time.perf_counter()-start))
    print(json.dumps(receipt))


if __name__ == '__main__':
    main()
