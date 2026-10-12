"""Independent CPU metadata reader; no execution on import, no actor imports."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path, cap=262144):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > cap:
        raise ValueError('Regular bounded metadata file required: ' + str(path))
    with path.open('rb') as stream:
        raw = stream.read(cap + 1)
    if len(raw) > cap:
        raise ValueError('Metadata cap exceeded')
    return json.loads(raw), dict(path=str(path.resolve()), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def distribution(values):
    ordered = sorted(values)
    def percentile(p):
        at = (len(ordered)-1)*p
        lo = int(at)
        return ordered[lo] + (ordered[min(lo+1, len(ordered)-1)]-ordered[lo])*(at-lo)
    return dict(count=len(values), min=min(values), median=percentile(.5), p95=percentile(.95), max=max(values), mean=sum(values)/len(values))


def inspect(experiment, closure=None):
    profile = experiment/'native-M2'/'decode-profile.json'
    failure = experiment/'startup-parent-failure-v1.json'
    if not profile.exists():
        result = dict(status='no_completed_decode_profile', distributions=None, measurement_claims=False)
        if failure.exists():
            row, ref = read(failure)
            result.update(failure=row['error'], failure_ref=ref, owner=row['owner'], terminal_cleanup_verified=row.get('terminal_cleanup_verified'))
        return result
    row, ref = read(profile)
    if closure is None:
        return dict(status='unjoined_profile_hold', profile_ref=ref, measurement_claims=False)
    joined, closure_ref = read(closure)
    owner = joined['owner']
    native = joined['native_metadata_closure']['requests']
    ids = {r['native_token_density_binding']['native_request_id'] for r in native}
    source = joined['expected_profile_source']
    assert row['schema'] == 'grpo31_actual_native_decode_stream_events_v1'
    assert row['pid'] == joined['native_pid'] and row['invocation_id'] == owner['invocation_id']
    assert row['source'] == source and source['method_inverse_verified'] is True
    assert row['restored_original_bound_method'] is True and row['error'] is None
    assert len(ids) == 2 and set(row['registered_requests']) == ids == set(row['finished_native_request_ids'])
    assert {r['seed'] for r in row['registered_requests'].values()} == {2026092900, 2026092901}
    assert all(r['requested_output'] == 2048 and r['policy_epoch'] == 'base' for r in row['registered_requests'].values())
    assert 0 < len(row['rows']) <= 64
    groups = {}
    for event in row['rows']:
        assert event['rows'] in (1, 2) and len(event['native_request_ids']) == event['rows']
        assert set(event['native_request_ids']) <= ids and event['scheduled_tokens'] == [1]*event['rows']
        assert event['policy_epoch'] == 'base' and isinstance(event['graph_mode'], str) and event['graph_mode']
        times = (event['cuda_ms'], event['host_begin'], event['host_end'])
        assert all(isinstance(v, (float, int)) and math.isfinite(v) for v in times)
        assert times[0] >= 0 and times[2] >= times[1]
        assert len(event['positions']) == event['rows']
        assert all(row['registered_requests'][rid]['prompt_tokens'] <= pos < 32768 for rid, pos in zip(event['native_request_ids'], event['positions']))
        key = 'M%d/%s' % (event['rows'], event['graph_mode'])
        group = groups.setdefault(key, dict(cuda_ms=[], host_dispatch_ms=[]))
        group['cuda_ms'].append(times[0])
        group['host_dispatch_ms'].append((times[2]-times[1])*1000)
    return dict(status='joined_bounded_decode_intervals', profile_ref=ref, closure_ref=closure_ref,
        distributions={k: {m: distribution(v) for m,v in g.items()} for k,g in groups.items()},
        scope=row['metric'], excludes=row['excludes'], speedup_claim=False,
        fullcycle_or_quality_qualified=False, full_32k_M2_capacity_qualified=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--experiment', type=Path, required=True)
    parser.add_argument('--closure', type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.experiment, args.closure), indent=2, sort_keys=True))
