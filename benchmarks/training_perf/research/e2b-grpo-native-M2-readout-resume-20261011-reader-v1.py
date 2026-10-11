"""Close the retained original native M2 diagnostic without loading GPU data."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
Q = 'e2b-grpo-original-K6-native-M2-prep-resume-20261011-'
P = 'e2b-grpo-original-K6-native-M2-root-resume-20261011-'
OUT = 'e2b-grpo-native-M2-readout-resume-20261011-'
LABEL = 'e2b_grpo_original_K6_native_M2_eager_screen_resume_20261011_gpu0_v1'
J = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL
PREP_SHA = 'fb272f0585f8745a804453019612dbb55bb7ae8e3d335324fff23769b0cb39dc'
PROVIDER_SHA = '2bd2086dfd979dcea74ba1d4695dd3cf297d2d65d08bdc534f5db108c56d0d75'
UUID = 'GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'


def require(ok, message):
    if not ok:
        raise ValueError(message)


class Reads:
    def __init__(self):
        self.values = {}; self.refs = {}; self.bytes = 0

    def raw(self, path, expected=None):
        path = Path(path)
        require(path.is_absolute() and path == path.resolve() and path.suffix in ('.py', '.json'), 'Canonical source/metadata only')
        require(path.is_relative_to(H) or path.is_relative_to(J), 'Named retained scope')
        if str(path) not in self.values:
            info = path.stat(); require(0 < info.st_size <= 16*2**20, 'Single metadata cap')
            raw = path.read_bytes(); require(len(raw) == info.st_size, 'Complete bounded read')
            self.bytes += len(raw); require(self.bytes <= 32*2**20, 'Aggregate metadata cap')
            self.values[str(path)] = raw
            self.refs[str(path)] = dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        ref = self.refs[str(path)]
        require(expected is None or ref['sha256'] == expected, 'Exact evidence SHA '+str(path))
        return self.values[str(path)]

    def read(self, path, expected=None):
        return json.loads(self.raw(path, expected))

    def pinned(self, ref):
        value = self.read(ref['path'], ref['sha256'])
        require(self.refs[ref['path']] == ref, 'Exact evidence path/bytes/SHA')
        return value


def run(reads):
    receipt = reads.read(J/'receipt.json'); launch = reads.read(J/'launch.json')
    require(receipt['label'] == LABEL and receipt['exit_code'] == 0 and receipt['reason'] == 'completed'
            and receipt['timed_out'] is False and receipt['gpus'] == [0], 'Completed diagnostic C0')
    actor = reads.read(J/'worker/native-M2-actor.json')
    require(actor['status'] == 'NATIVE_M2_REQUESTS_RETAINED' and actor['UUID'] == UUID and actor['physical_GPU'] == 0
            and actor['optimizer_updates'] == 0 and all(actor[k] is False for k in
            ('sampling_arithmetic_changed', 'learner_launched', 'real_episode_or_grader_launched',
             'performance_qualified', 'whole_cycle_qualified', 'quality_qualified', 'automatic_promotion')), 'Native diagnostic scope')
    admitted = reads.read(H/(P+'plan-v1.json'), actor['plan_sha256'])
    executed = reads.read(J/'worker/executed-plan.json')
    require(executed == dict(admitted, current_root_boot_id=actor['boot_id']), 'Exact executed plan plus admitted boot')
    prep = reads.pinned(admitted['source_preparation'])
    require(admitted['source_preparation']['sha256'] == PREP_SHA and prep['source_count'] == 147
            and admitted['arms'] == ['native_M2'] and admitted['gpus'] == [0] and admitted['UUID'] == UUID,
            'Exact original native M2 preparation and allocation')
    expected_sources = dict(prep['source_sha256'], **{str(H/(Q+'preparation-v1.json')): PREP_SHA})
    job = reads.read(J/'job.json')
    require(admitted['source_sha256'] == expected_sources and launch['source_sha256'] == job['source_sha256']
            and all(job['source_sha256'].get(path) == digest for path,digest in expected_sources.items())
            and launch['job_sha256'] == reads.refs[str(J/'job.json')]['sha256']
            and launch['boot_id'] == actor['boot_id'] and launch['uuids'] == [UUID]
            and receipt['command'] == launch['command'] == [arg.replace('{output}', str(J/'worker')) for arg in job['command']],
            'Exact launched source and expanded queue command registry')
    for path,digest in job['source_sha256'].items():
        if path not in expected_sources:
            reads.raw(path,digest)
    for suffix in ('actor-review-v1.json', 'assembly-review-v1.json'):
        review = reads.read(H/(P+suffix))
        require(review['source_review_passed'] and not review['blockers']
                and review['preparation'] == admitted['source_preparation']
                and review['reviewed_source_sha256'] == prep['source_sha256'], 'Reuse exact full source review')
    authority = reads.pinned(admitted['current_root_authority'])
    packet = reads.pinned(admitted['original_eight_request_packet'])
    require(authority['boot_id'] == actor['boot_id'] and authority['source_preparation'] == admitted['source_preparation']
            and authority['actor_packet'] == admitted['original_eight_request_packet']
            and authority['checkpoint_identity'] == packet['checkpoint_identity']
            and authority['full_checkpoint_sha256'] == packet['identity']['base_checkpoint_sha256']
            and all(authority[k] is True for k in ('root_authorized_once', 'source_review_passed',
             'current_checkpoint_and_adapter_authority_complete', 'current_GPU0_lease_and_owner_admission_complete',
             'original_model_header_preflight_retained')), 'Earned model/adapter/source/owner authority reused')
    require(actor['entry_sha256'] == prep['source_sha256'][str(H/(Q+'worker-v1.py'))], 'Actual worker source')
    def rpc(name):
        envelope = reads.read(J/('worker/'+name+'.json'))
        require(envelope['HTTP_status'] == 200, 'Successful native metadata RPC')
        result = json.loads(envelope['response_utf8'])['results']; require(len(result) == 1, 'TP1 RPC result')
        return result[0]
    head = rpc('realized-head'); resident = rpc('resident-adapter'); witness = rpc('M2.sampler'); arm = rpc('M2.arm')
    pid = head['worker_pid']
    require(pid == resident['worker_pid'] == witness['worker_pid'] == arm['worker_pid']
            and arm['armed'] is True and head['CUDA_VISIBLE_DEVICES'] == UUID
            and head['realized_head_dtype'] == 'torch.float32' and head['realized_soft_cap'] == 30
            and head['realized_scale'] == 1 and head['realized_logits_as_input'] is False
            and head['head_weight_dtype'] == 'torch.bfloat16' and head['head_weight_shape'] == [262144,1536]
            and head['classic_runner'] is True and head['enforce_eager'] is True
            and head['async_scheduling'] is False and head['max_model_len'] == 32768
            and head['native_M2']['provider_sha256'] == PROVIDER_SHA
            and head['native_M2']['max_num_seqs'] == 6 and head['native_M2']['max_num_batched_tokens'] == 4096,
            'Actual original head and native eager capacity')
    require(resident['adapter_sha256'] == packet['identity']['adapter_sha256']
            and resident['adapter_id'] == 1 and resident['adapter_projection_count'] == 50
            and all(resident[k] is True for k in ('actual_adapter_bytes_loaded', 'actual_nonzero_B_bytes_loaded',
                                                'unused_slices_and_padding_zero')), 'Actual resident nonzero adapter')
    ctl_path = H/(Q+'controller-v1.py'); raw = reads.raw(ctl_path, prep['source_sha256'][str(ctl_path)])
    provider_path = H/(Q+'provider-v1.py'); reads.raw(provider_path, PROVIDER_SHA)
    ctl = ModuleType('_retained_native_M2_controller'); ctl.__file__ = str(ctl_path)
    exec(compile(raw, str(ctl_path), 'exec'), vars(ctl))
    rows = ctl.operands(); report = reads.read(J/'worker/M2.requests.json')
    require(report['witness'] == witness and report['observer_overhead_included'] is True, 'Exact actual RPC and report witness')
    decision = ctl.verify(witness, rows, report['HTTP'], report['native_terminals'], pid)
    require(report['decision'] == decision and decision['native_M2_progress_screen_passed'] is True, 'Independent original native validator')
    for row, terminal in zip(rows, report['native_terminals']):
        actual = reads.read(J/'worker/engine-terminals'/(row['external_request_id']+'.json'))
        require(actual == terminal and terminal['API_server_pid'] == actor['actor_PID']
                and terminal['serving_source_sha256'] in expected_sources.values()
                and terminal['observer_source_sha256'] in expected_sources.values(), 'Actual terminal API/source join')
    for request in witness['requests']:
        for step in request['steps'] + request['discarded_prefill_steps']:
            commit = step['commit_observation']
            require(step['requested_and_effective_neutral'] is True and step['full_vocab_logits_byte_equal'] is True
                    and step['raw_FP32_logits_sha256'] == step['actual_TopKTopP_input_sha256']
                    and commit['source_sha256'] == expected_sources[commit['source']],
                    'Every native neutral q and owned commit source')
    stopped = actor['stopped_owned_processes']; final = actor['final_snapshot']
    require(any(x['pid'] == actor['actor_PID'] and x['start_ticks'] == actor['actor_start_identity']['start_ticks'] for x in stopped)
            and any(x['pid'] == pid for x in stopped) and not final['active_lab_jobs']
            and all(x['type'] == 'G' for gpu in final['gpus'].values() for x in gpu['owners']), 'Owned cleanup recorded')
    queue = json.loads(subprocess.check_output(['/usr/bin/python3', str(ROOT/'benchmarks/training_perf/gpu_queue.py'), 'status'], timeout=10))
    require(queue['availability'] == {str(i): ['free',False] for i in range(6)} and not queue['running']
            and not queue['pending'] and not queue['orphaned_jobs'] and queue['sensing_error'] is None, 'Fresh lease-aware release')
    calls = witness['calls']; simultaneous = sum(len(c['rows']) == 2 and all(r['decode'] and not r['discard'] for r in c['rows']) for c in calls)
    return dict(schema='e2b_original_K6_native_M2_root_diagnostic_qualification_v1', passed=True,
        source_review_passed=True, C0_exit_code=0, leases_released=True, owned_cleanup_complete=True,
        original_request_pair_only=True, native_q_RNG_commit_validation_passed=True, actual_M2_progress_passed=True,
        native_sampler_arithmetic_changed=False, B1_fusion_installed=False,
        source_preparation=admitted['source_preparation'], provider_sha256=PROVIDER_SHA,
        request_readout=reads.refs[str(J/'worker/M2.requests.json')], completed_utc=receipt['finished_utc'],
        refreshed_utc=datetime.now(timezone.utc).isoformat(), native_sampler_calls=len(calls),
        simultaneous_committed_two_row_decode_calls=simultaneous,
        requests=[dict(K6_index=r['K6_index'], seed=r['seed'], completion_tokens=len(t['token_ids']),
                       request_render_sha256=r['request_render_sha256']) for r,t in zip(rows, report['native_terminals'])],
        request_contract='Original logical bodies/seeds; original HTTP serializer changes UTF8 whitespace, wire byte equality unclaimed',
        owned_processes=stopped, fresh_queue_snapshot=queue, evidence=reads.refs, logical_metadata_source_bytes=reads.bytes,
        observer_overhead_included=True, numerical_qualified=False, pilot_training_quality_qualified=False,
        broader_quality_qualified=False, whole_cycle_qualified=False, performance_qualified=False,
        MFU=None, DRAM_bandwidth=None, PCIe_bandwidth=None, board_energy=None, comparable_speedup=None,
        decision='Native original request M2 progress verified; admit matched passive timing preparation only')


def main():
    if os.sys.argv[1:] != ['--read']:
        print(json.dumps(dict(default_off=True, actual_reads=0))); return
    require(os.sched_getaffinity(0) == {46} and os.environ.get('CUDA_VISIBLE_DEVICES') == '' and
            all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')), 'Declared CPU46 resource scope')
    resource.setrlimit(resource.RLIMIT_AS, (2**30,2**30)); began = time.monotonic(); reads = Reads()
    result = run(reads); result['resources'] = dict(CPU=46, wall_seconds=time.monotonic()-began,
        peak_rss_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    output = H/(OUT+'qualification-v1.json')
    with output.open('x') as handle: json.dump(result,handle,indent=2,allow_nan=False);handle.write('\n')
    output.chmod(0o444)
    print(json.dumps(dict(passed=True,output=str(output),simultaneous_decode_calls=result['simultaneous_committed_two_row_decode_calls'],
                         requests=result['requests'],resources=result['resources'])))


if __name__ == '__main__': main()
