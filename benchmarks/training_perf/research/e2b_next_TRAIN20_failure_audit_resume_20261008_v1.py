"""Bounded small-metadata TRAIN20 failure/ownership audit; no episode arrays."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/e2b_next_TRAIN20_K6_collectors_resume_20261008_gpu0_v2'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
ref = lambda p: dict(path=str(Path(p).absolute()),sha256=sha(p))
read = lambda p: json.loads(Path(p).read_text())


def main():
    assert os.sched_getaffinity(0) == {44} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    assert all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    began = time.monotonic();resource.setrlimit(resource.RLIMIT_AS,(128*2**20,128*2**20));signal.alarm(115)
    cycle = JOB/'worker/cycle'
    paths = dict(receipt=JOB/'receipt.json',controller=JOB/'worker/next-TRAIN-collector-controller.json',
        parent=cycle/'full-cycle-parent.json',rejection=cycle/'cpu-partition-rejection.json',bindings=cycle/'cpu-partition-bindings.jsonl',
        activation_rpc=cycle/'rpc2.json',adapter_rpc=cycle/'rpc3.json')
    receipt,controller,parent,rejection = [read(paths[k]) for k in ('receipt','controller','parent','rejection')]
    assert receipt['exit_code'] == 1 and not receipt['timed_out'] and receipt['reason'] == 'completed'
    assert controller['status'] == 'NEW_REAL_GROUP_FAILURE_RETAINED' and controller['collection_returned'] is False
    assert parent['status'] == 'failed' and parent['task_id'] == 'rich_3777' and parent['cleanup_errors'] == []
    assert rejection['reason'] == 'owned session ancestry disappeared during admission' and rejection['pid'] == rejection['ancestor'] == 912284
    assert parent['phases'][-1]['phase'] == 'collector2' and parent['phases'][-1]['exit_code'] == -15
    proc = {}
    for entry in parent['stopped_owned_processes']:
        pid,ticks = entry['pid'],entry['start_ticks'];path = Path('/proc')/str(pid)
        exists = path.exists();live = None
        if exists:
            fields = (path/'stat').read_text().rsplit(')',1)[1].split()
            live = dict(start_ticks=int(fields[19]),state=fields[0],ppid=int(fields[1]),pgid=int(fields[2]),sid=int(fields[3]))
        proc[str(pid)] = dict(recorded_start_ticks=ticks,proc_present_now=exists,current_identity=live,
                             recorded_birth_present_now=exists and live['start_ticks'] == ticks)
    for pid in (908116,908637,909924,911190,912284):
        proc.setdefault(str(pid),dict(proc_present_now=(Path('/proc')/str(pid)).exists()))
    adapter = read(paths['adapter_rpc']);activation = read(paths['activation_rpc'])
    for rpc in (adapter,activation):
        assert hashlib.sha256(rpc['response_utf8'].encode()).hexdigest() == rpc['response_sha256']
    actor = json.loads(adapter['response_utf8'])['results'][0]
    assert actor['worker_pid'] == 908301 and actor['actual_adapter_bytes_loaded'] is True and actor['actual_nonzero_B_bytes_loaded'] is True
    neutral = json.loads(activation['response_utf8'])['results'][0]
    assert neutral['all_passed'] is True and all(neutral['decode_graph_observation'][k] is True for k in
        ('model_forward_restored','wrapper_call_restored','replay_restored','native_sampler_restored'))
    attempts = {}
    for index in range(3):
        directory = cycle/('attempt'+str(index))
        present = {k:(directory/k).exists() for k in ('e2b-episode.json','environment-reset.json','grader-result.json','trajectory.json','density-calls.json','verification_pytest.log')}
        gates = [json.loads(read(cycle/('attempt'+str(index)+'-actor-gate'+str(gate)+'.json'))['response_utf8'])['results'][0] for gate in (0,1)]
        assert all(g['worker_pid'] == 908301 and g['observed_buffer_sha256'] == actor['observed_buffer_sha256'] for g in gates)
        grade = read(directory/'grader-result.json') if present['grader-result.json'] else None
        if grade is not None:assert grade['pytest_exit_code'] == 1 and grade['resolved'] is False
        attempts[str(index)] = dict(top_level_presence=present,chat_HTTP_files=[i for i in range(8) if (directory/('chat'+str(i)+'.http.json')).exists()],
            authoritative_grader=grade,actor_worker_pid=908301,actor_buffer_sha256=actor['observed_buffer_sha256'],
            strict_episode_semantic_audit_performed=False,qualified_for_K6=False)
    assert attempts['0']['top_level_presence']['e2b-episode.json'] and attempts['1']['top_level_presence']['e2b-episode.json']
    assert not any(attempts['2']['top_level_presence'][k] for k in ('e2b-episode.json','environment-reset.json','grader-result.json'))
    result = dict(status='ACTUAL_TRAIN20_FIRST_FAILURE_METADATA_AND_OWNED_CLOSURE_AUDIT',actual_job=str(JOB),actual_inputs={k:ref(v) for k,v in paths.items()},
        first_failure=dict(reason=rejection['reason'],observed_target_pid=912284,missing_ancestor_pid=912284,
            source_branch='Strict bind_roles loop second process_identity(target) after its initial identity/session checks; missing /proc maps to ProcessLookupError.',
            measured_affinity_escape=False,classification='Retained guard rejection on disappearing target; target-exit race supported by source branch.',
            exact_initial_target_birth_and_session_exported=False,target_current_proc_absent=not(Path('/proc/912284').exists()),
            no_claim_of_exact_target_session_or_exit_status=True),
        actual_actor=dict(worker_pid=908301,resident_adapter_rpc=ref(paths['adapter_rpc']),all_attempt_gates_same_worker_and_buffers=True,
            activation_neutral_witness_passed=True,legacy_activation_capture_error_retained=neutral['steps'][0]['legacy_capture_error']),
        parent_owned_cleanup_errors=parent['cleanup_errors'],owned_process_stop_receipt=parent['stopped_owned_processes'],current_owned_proc_checks=proc,
        every_recorded_owned_birth_absent_now=not any(x.get('recorded_birth_present_now',False) for x in proc.values()),
        retained_container_closures_all_already_absent=all(x.get('already_absent') is True for x in parent['owned_container_closures']),
        retained_GPU0_final_snapshot=parent['final_resource_snapshot']['gpus']['0'],current_GPU_or_Docker_ownership_requeried=False,
        completed_file_records=[0,1],indeterminate_attempt_indices=[2],unstarted_indices=[3,4,5],attempts=attempts,
        all6_qualified=False,population_variance=None,optimizer_updates=None,automatic_promotion=False,
        source=ref(__file__),source_pin_references={name:ref(HERE/name) for name in
            ('e2b_offpolicy_parent_session_resume_20261008.py','e2b_offpolicy_parent_resume_20261008.py',
             'e2b_next_TRAIN20_parent_session_target_exit_resume_20261008_v1.py',
             'e2b-next-TRAIN20-target-exit-guard-CPU-proof-resume-20261008-v1.json')},
        partial_readout_ready=dict(reader=ref(HERE/'e2b_next_TRAIN20_readout_resume_20261008_v2.py'),
            preparation=ref(HERE/'e2b-next-TRAIN20-readout-resume-20261008-preparation-v2.json'),
            original_reader_already_allows_C1_and_emits_PARTIAL_NEW_TRAIN_GROUP_FAILURE_RETAINED=True,
            root_actual_operation_binding_and_CPU_resource_admission_required=True,
            preserve_all_original_episode_q_graph_step_budget_reset_image_and_cleanup_gates=True,
            original_budget=dict(CPU=1,RAM_bytes=2*2**30,worker_seconds=110,outer_seconds=120),
            no_completed0_or1_replay=True,attempt2_authoritative_grader_exit_status_unavailable=True,
            cannot_manufacture_attempt2_episode_reset_or_reward_from_pytest_log=True,
            no_resume_GPU_dispatch_or_actor_restart_admitted=True),
        episode_or_sampler_or_density_arrays_read_or_hashed=0,GPU_HTTP_Docker_model_framework_calls=0,
        CPU=dict(affinity=[44],math_threads=1,AS_limit_bytes=128*2**20,peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
            seconds=time.monotonic()-began,metadata_observation_wall_ns=time.time_ns()))
    assert result['CPU']['peak_RSS_bytes'] <= 128*2**20 and result['CPU']['seconds'] < 120
    output = HERE/'e2b-next-TRAIN20-failure-audit-resume-20261008-result-v1.json'
    with output.open('x') as f:json.dump(result,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    signal.alarm(0)
    print(json.dumps(dict(result=ref(output),status=result['status'],owned_births_absent=result['every_recorded_owned_birth_absent_now'],peak_RSS_bytes=result['CPU']['peak_RSS_bytes'])))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__);parser.add_argument('--run',action='store_true')
    if parser.parse_args().run:main()
    else:print('{"dispatch_allowed":false,"GPU_HTTP_Docker_calls":0}')
