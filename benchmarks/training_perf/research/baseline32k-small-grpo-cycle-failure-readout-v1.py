"""CPU-only retained diagnosis of the interrupted task31 small GRPO cycle."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
JOB = ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/baseline32k-small-grpo-TRAIN31-fullcycle-v2'


def readout():
    sources = {}
    def raw(path):
        value = path.read_bytes()
        assert len(value) <= 32 * 2**20
        sources[str(path)] = dict(bytes=len(value), sha256=hashlib.sha256(value).hexdigest())
        return value
    def read(path):
        return json.loads(raw(path))
    def rows(path):
        return [json.loads(line) for line in raw(path).splitlines()]

    worker, attempt = JOB/'worker', JOB/'worker/attempt0'
    receipt, parent = read(JOB/'receipt.json'), read(worker/'full-cycle-parent.json')
    packet, counters = read(worker/'runtime-packet.json'), read(worker/'counter-closure.json')
    trajectory = read(attempt/'trajectory.json')
    requests, training = rows(attempt/'context_requests.jsonl'), rows(attempt/'training_calls.jsonl')
    calls = []
    for path in sorted(attempt.glob('chat*.sampler.json')):
        sampler = json.loads(read(path)['response_utf8'])['results'][0]
        http_path = path.with_name(path.name.replace('.sampler.json','.http.json'))
        http = read(http_path)
        response = json.loads(http['response_utf8'])
        terminal_path = worker/'engine-terminals0'/(response['id']+'.json')
        terminal = read(terminal_path)
        assert terminal['finished'] and terminal['token_ids'] == response['choices'][0]['token_ids']
        assert len(sampler['steps']) == len(terminal['token_ids']) and sampler['all_passed']
        calls.append(dict(chat=path.stem, request_id=response['id'],
            prompt_tokens=len(terminal['prompt_token_ids']), returned_tokens=len(terminal['token_ids']),
            finish_reason=terminal['finish_reason'], neutral_sampler_passed=sampler['all_passed'],
            discarded_prefill_calls=len(sampler['discarded_prefill_steps']),
            sampler_path=str(path), HTTP_path=str(http_path), terminal_path=str(terminal_path)))
    arm = read(attempt/'chat6.arm.json')
    arm_args = arm['args']
    assert arm_args[0] not in {call['request_id'] for call in calls}
    missing = ['density-calls.json','capture-failure.json','e2b-episode.json','agent.patch',
               'environment-reset.json','grader-result.json']
    assert all(not (attempt/name).exists() for name in missing)
    phase = next(row for row in parent['phases'] if row['phase']=='collector0')
    assert parent['error']=='ValueError: collector0 child deadline exceeded'
    assert phase['exit_code']==-15 and 120 <= phase['seconds'] < 123
    assert len(requests)==7 and len(training)==len(calls)==6
    assert all(row['request_kind']=='agent' for row in requests)
    assert trajectory['info']['config']['agent']['step_limit']==8
    assert trajectory['info']['config']['agent']['wall_time_limit_seconds']==0
    samples = rows(worker/'pm/gpu0-0/capture.jsonl')
    summary = next(row for row in reversed(samples) if row.get('type')=='summary')
    assert counters['errors']==[] and counters['records'][0]['exit_code']==0
    assert summary['accepted_samples']==1219 and summary['incomplete_trailing_samples']==0
    source_parent = HERE/'e2b_full_cycle_parent_v3.py'
    source_episode = HERE/'e2b_public_episode_v1.py'
    raw(source_parent);raw(source_episode)
    return dict(schema='baseline32k_small_grpo_task31_interrupted_cycle_failure_readout_v1',
        job=str(JOB), finished_utc=receipt['finished_utc'], job_exit_code=receipt['exit_code'],
        queue_timeout=False, parent_status=parent['status'], first_cause=parent['error'],
        collector_seconds=phase['seconds'], collector_exit_code=phase['exit_code'],
        parent_seconds=parent['complete_parent_wall_seconds'],
        root_cause='Inherited Parent._collect waits 120 seconds and then terminates its still-running collector. Parent3300 and queue3600 did not expire.',
        episode_naturally_completed=False, naturally_graded_reward=None,
        training_rollout_admissible=False, complete_cycle_result=False,
        pending_request=dict(index=6, external_id=arm_args[0], armed=True,
            HTTP_retained=False,sampler_retained=False,engine_terminal_retained=False),
        completed_acting_calls=calls, completed_training_rows=len(training),
        request_count=len(requests), maximum_actual_prompt_tokens=max(row['input_tokens'] for row in requests),
        maximum_reserved_combined_tokens=max(row['combined_reserved_tokens'] for row in requests),
        trajectory=dict(api_calls=trajectory['info']['model_stats']['api_calls'],
            messages=len(trajectory['messages']),
            tool_bearing_responses=sum(bool(row.get('extra',{}).get('actions')) for row in trajectory['messages']),
            format_errors=[dict(message_index=i,type=row['extra']['interrupt_type'],
                finish_reason=row['extra']['response']['choices'][0]['finish_reason'])
                for i,row in enumerate(trajectory['messages']) if 'interrupt_type' in row.get('extra',{})],
            configured_steps=8, internal_wall_deadline_seconds=0,
            natural_submission_observed=False,natural_step_or_format_limit_exit_observed=False),
        missing_closure_artifacts=missing,
        compactor=dict(observed_requests=0,closed_episode_absence_proof=False,
            scope='All seven retained context requests are acting requests; interrupted episode is not a complete compactor-coverage proof.'),
        counter_capture=dict(successful_finalization=True, errors=[],
            accepted_samples=summary['accepted_samples'],covered_seconds=summary['covered_ns']/1e9,
            covered_dram_gb_s=summary['covered_dram_gb_s'],
            GPU0_nominal_dram_pct=100*summary['covered_dram_gb_s']/1792,
            whole_cycle_MFU_pct=None,qualified_complete_cycle=False,
            scope='Partial actor interval including observer and permitted graphics; no learner work, no600s baseline, ROI edges and overhead unknown.'),
        cleanup=dict(containers=parent['owned_container_closures'],errors=parent['cleanup_errors'],
            worker_state_resumable=False,
            reason='Collector/actor processes and container were terminated; no live request RNG/control state or closed rollout was exported.'),
        source_seams=[dict(path=str(source_parent),line=591,
            code="self.wait(process, 120, f'collector{index}')"),
            dict(path=str(source_parent),line=496,code="require(time.monotonic()-began < seconds, label+' child deadline exceeded')"),
            dict(path=str(source_episode),line=133,
                finding='Patch collection, original grader, density closure and e2b-episode occur only after run_mini returns.')],
        canonical_continuation=dict(partial_status='Retain immutable failed infrastructure attempt; reward unknown.',
            same_task_and_seeds_retry_allowed=True,
            reason='No earned reward or complete rollout exists; a declared deadline repair can retry the same canonical task31 and seed tuple with a new cycle identity.',
            preserve=['actor checkpoint/alias/math','task31 fastapi_9425','original six seeds',
                'eight acting requests','512 output cap','30s tool limit','original grader/rewards/skips/objective'],
            required_delta='Explicit external collector process lifetime360; retain original diagnostic120 separately. Version and pin source/packet before retry.',
            forbidden=['manufacture reward0 from interruption','grade partial as original natural episode',
                'train partial density rows','reuse failed directory as fresh reset','choose tasks/seeds based on observed reward',
                'reroll earned rewards','promote partial metrics as qualified cycle']),
        baseline_binding=packet['baseline_binding'], evidence=sources,
        CPU_only=True, GPU_calls=0, Docker_calls=0, model_payload_reads=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--readout',action='store_true')
    args=parser.parse_args()
    if args.readout:
        value=readout()
        path=HERE/'baseline32k-small-grpo-cycle-failure-readout-v1.json'
        path.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(path=str(path),first_cause=value['first_cause'],
            naturally_completed=False,reward=None,qualified_cycle=False)))
    else:
        print('{"default_off":true,"GPU_calls":0,"Docker_calls":0}')
