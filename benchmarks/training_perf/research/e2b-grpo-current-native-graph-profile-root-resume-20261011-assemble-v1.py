"""Root-only source assembly for one original native decode diagnostic."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'e2b-grpo-current-native-graph-profile-root-resume-20261011-'
PROFILE = 'e2b-grpo-current-native-graph-profile-next-resume-20261011-'
LABEL = 'e2b_grpo_current_native_graph_profile_original_request_resume_20261011_gpu0_v1'
HELPER = HERE / 'e2b-grpo-private-expand-root-assembly-resume-20261011-assemble-v1.py'
HELPER_SHA = '1ffdd61d9ddb188682ce235b3f508d4e50dec7fcf1a5425ac31e7486514a1685'


def load(path, digest):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == digest
    module = ModuleType(path.stem)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), vars(module))
    return module


def assemble():
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert os.sched_getaffinity(0) == {47}
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'))
    started = time.monotonic()
    helper = load(HELPER, HELPER_SHA)
    reads = helper.Reads()

    def pin(path):
        raw = reads.raw(str(path))
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    def metadata(path):
        ref = pin(path)
        return reads.metadata(ref), ref

    def save(suffix, value):
        path = HERE / (PREFIX + suffix)
        raw = helper.encoded(value)
        assert not path.exists() and not path.is_symlink() and len(raw) < 2**21
        with path.open('xb') as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        path.chmod(0o444)
        return helper.ref(str(path), value)

    cost, cost_ref = metadata(HERE / (PREFIX + 'cost-v1.json'))
    assert cost['schema'] == 'e2b_current_native_graph_profile_root_cost_v1'
    assert cost['decision'] == 'original_native_graph_decode_diagnostic_only'
    prep, prep_ref = metadata(HERE / (PROFILE + 'preparation-v1.json'))
    review, review_ref = metadata(HERE / 'e2b-grpo-current-native-graph-profile-independent-resume-20261011-review-v1.json')
    assert review['source_review_passed'] is True and review['blockers'] == []
    assert cost['limits'] == prep['limits'] and len(prep['original_actor_source_sha256']) == 127
    expected = {**prep['source_sha256'], prep_ref['path']: prep_ref['sha256']}
    assert all(review['reviewed_source_sha256'].get(path) == digest for path, digest in expected.items())
    actual = {path: hashlib.sha256(reads.raw(path)).hexdigest() for path in prep['source_sha256']}
    assert actual == prep['source_sha256']
    original_prep = reads.metadata(helper.PREP)
    actor_review = reads.metadata(helper.REVIEW)
    identity = reads.metadata(helper.IDENTITY)
    interpreter = reads.metadata(helper.INTERPRETER_IDENTITY)
    original = reads.metadata(original_prep['retained_original_packet'])
    sys.path.insert(0, str(HERE))
    owners = load(HERE / 'e2b_owner_snapshot_v2.py', actual[str(HERE / 'e2b_owner_snapshot_v2.py')])
    queue = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT / 'benchmarks/training_perf/gpu_queue.py'), 'status'], text=True))
    assert queue['availability'] == {str(i): ['free', False] for i in range(6)}
    assert not queue['running'] and not queue['pending'] and not queue['orphaned_jobs'] and not queue['paused']
    assert queue['sensing_error'] is None
    compute = owners.compute_snapshot()
    live = owners.sample(owners.LAB)
    external = live['gpus'][0]['owners']
    assert all(o['pid'] == 5383 and o['type'] == 'G' for o in external)
    assert not any(row['uuid'] == helper.UUID or row['pid'] == 5383 for row in compute['rows'])
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 18080))
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    allowed = [dict(gpu=0, pid=o['pid'], type='G', identity=owners.process_identity(o['pid']), compute_uuids=[]) for o in external]
    dispatch, _ = metadata(HERE / 'e2b-grpo-private-expand-root-assembly-resume-20261011-root-fresh-dispatch-v1.json')
    dispatch.update(boot_id=boot, observed_monotonic_ns=time.monotonic_ns(), queue_snapshot=queue,
        allowed_external_owners=allowed, owner_snapshot=dict(gpus=[dict(index=0, uuid=helper.UUID, owners=[dict(pid=o['pid'], type='G') for o in external])]),
        process_identities={str(o['pid']): o['identity'] for o in allowed}, compute_snapshot=compute,
        disk_headroom_bytes=shutil.disk_usage(ROOT).free,
        evidence_refs=dict(profile_root_cost=cost_ref, large_owned_cleanup=pin(HERE / 'grpo31-root-bounded-startup-resume-20261011-root-owned-recovery-result-v3b.json')))
    assert dispatch['disk_headroom_bytes'] >= 4 * 2**30
    dispatch_ref = save('fresh-dispatch-v1.json', dispatch)
    helper.OUTPUTS = {k: str(HERE / (PREFIX + k + '-v1.json')) for k in ('packet', 'authority', 'plan', 'manifest', 'result')}
    script_ref = pin(Path(__file__))
    decision_ref = save('decision-v1.json', dict(schema='root_native_profile_original_actor_construction_v1', root_authorized_once=True,
        frozen_helper=pin(HELPER), callable='construct', changed_helper_data_only=dict(OUTPUTS=helper.OUTPUTS),
        original_actor_preparation=helper.PREP, original_actor_review=helper.REVIEW,
        fresh_dispatch=dispatch_ref, root_cost=cost_ref, actual_assembly_entry=script_ref,
        scope='Reuse audited pure constructor; original CLI main is not invoked; discard its unused pair manifest. Separate native-only profile permit selects one arm.'))
    context = dict(boot_id=boot, monotonic_ns=time.monotonic_ns(), model_stat=helper.same_stat(identity['model']['path']),
        adapter_stat=helper.same_stat(identity['adapter']['path']), interpreter_realpath=str(Path(helper.INTERPRETER).resolve()),
        interpreter_stat=helper.same_stat(helper.INTERPRETER), source_sha256={k: actual[k] for k in original_prep['source_sha256']})
    products = helper.construct(original_prep, actor_review, identity, original, dispatch, interpreter, context,
        dict(dispatch=dispatch_ref, decision=decision_ref, cost=cost_ref, assembly_script=script_ref))
    refs = {k: save(k + '-v1.json', products[k]) for k in ('packet', 'authority', 'plan')}
    assert products['plan']['source_sha256'] == prep['original_actor_source_sha256']
    admission_ref = save('source-admission-v1.json', dict(passed=True, profile_preparation=prep_ref, independent_review=review_ref,
        profile_source_sha256=expected, arm='native', framework_GPU_calls=0,
        accounted_source_metadata_read_bytes=reads.bytes, frozen_actor_constructor=pin(HELPER), actor_products=refs))
    permit_path = HERE / (PREFIX + 'permit-v1.json')
    output = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs' / LABEL / 'worker'
    cores = sorted(os.sched_getaffinity(queue['daemon_pid']))[:3]
    assert cores == [0, 1, 2] and not output.exists()
    permit = dict(schema='e2b_current_native_graph_profile_root_permit_v1', root_authorized_once=True, dispatch_admitted=True,
        default_off=False, arm='native', cost_limits=prep['limits'], permit=str(permit_path), output=str(output), boot_id=boot,
        UUID=helper.UUID, allocated_cores=cores, issued_monotonic_ns=time.monotonic_ns(), profile_preparation=prep_ref,
        profile_source_sha256=expected, independent_review=review_ref, root_source_admission=admission_ref, root_cost=cost_ref,
        actor_plan=refs['plan'], current_actor_authority=refs['authority'], fresh_dispatch=dispatch_ref,
        performance_qualified=False, quality_qualified=False, whole_cycle_qualified=False, automatic_promotion=False)
    permit_ref = save('permit-v1.json', permit)
    manifest = dict(label=LABEL, kind='diagnostic', gpus=[0], cpu_threads=3, worker_threads=1, max_ram_gib=50,
        max_gpu_memory_mib={'0': 30720}, timeout_seconds=270,
        command=[helper.INTERPRETER, str(HERE / (PROFILE + 'worker-v1.py')), '--run', '--permit', str(permit_path),
                 '--permit-sha', permit_ref['sha256'], '--output', '{output}'],
        source_sha256={**expected, **{ref['path']: ref['sha256'] for ref in [*refs.values(), dispatch_ref, decision_ref,
            cost_ref, review_ref, admission_ref, permit_ref, script_ref]}},
        decision='One native original graph1 request, delayed16-step profiler diagnostic; profiled timing excluded from performance comparisons; no candidate, learner, quality or complete-cycle gain',
        current_boot_id=boot, artifact_sampled_cap_bytes=prep['limits']['artifact_bytes'], raw_trace_stat_cap_bytes=prep['limits']['raw_trace_bytes'],
        dispatch_requires_fresh_owner_and_queue_recheck=True, GPU6_excluded=True)
    manifest_ref = save('manifest-v1.json', manifest)
    result = dict(passed=True, schema='root_native_graph_profile_source_assembly_v1', products=refs, permit=permit_ref,
        manifest=manifest_ref, source_admission=admission_ref, CPU_wall_seconds=time.monotonic()-started,
        accounted_source_metadata_read_bytes=reads.bytes, model_header_adapter_DSO_trace_GPU_framework_bytes=0,
        actor_sources=127, profile_sources=len(expected), leases_acquired=0, services_started=0, runtime_earned=False)
    print(json.dumps(save('result-v1.json', result)))


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    if sys.argv[1:] == ['--assemble']:
        assemble()
    else:
        assert not sys.argv[1:]
        print(json.dumps(dict(default_off=True, outputs_created=0, services_started=0)))
