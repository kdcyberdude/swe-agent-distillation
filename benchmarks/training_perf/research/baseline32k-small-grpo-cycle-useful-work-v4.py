"""Count closed actual task31 acting/learner geometry without framework/model reads."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
from e2b_reboot_committed_sampler_resume_20261008 import validate_committed


def require(ok,message):
    if not ok: raise ValueError(message)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def load(name):
    path=HERE/name;spec=importlib.util.spec_from_file_location(path.stem.replace('-','_'),path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def build(worker):
    began=time.monotonic();worker=worker.resolve()
    parent=json.loads((worker/'full-cycle-parent.json').read_text())
    require(parent['status']=='full_cycle_pass' and not parent['cleanup_errors']
            and (worker/'counter-closure.json').exists(),'Actual parent and measurement closure required')
    packet=json.loads((worker/'runtime-packet.json').read_text())
    prefix_ref=parent['baseline_binding']['resume_epoch']['prefix'];require(sha(prefix_ref['path'])==prefix_ref['sha256'],'Prefix pin changed')
    prefix=json.loads(Path(prefix_ref['path']).read_text());acting=load('baseline32k-small-grpo-cycle-flops-v1.py');learner=load('baseline32k-small-grpo-cycle-learner-flops-v1.py')
    argv=packet['actor']['argv']+packet['actor_overrides']
    require(not any('kv-sharing-fast-prefill' in value or 'kv_sharing_fast_prefill' in value for value in argv),'Fast-prefill route needs selected-row evidence')
    cache=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm/config/cache.py'
    require('kv_sharing_fast_prefill: bool = False' in cache.read_text(),'Original false fast-prefill default required')
    rollouts,reports,episodes=[],[],[];sources={}
    for index in range(6):
        ref=prefix['records'][index] if index<2 else dict(path=str(worker/f'attempt{index}/e2b-episode.json'))
        path=Path(ref['path']);require(path.stat().st_size<=32*2**20,'Bounded closed episode required')
        raw=path.read_bytes();digest=hashlib.sha256(raw).hexdigest()
        require(ref.get('sha256',digest)==digest,'Immutable episode pin changed')
        row=json.loads(raw);del raw;sources[str(path)]=digest
        require(row['attempt_index']==index and row['seed']==731731+index
                and row['cycle_id']==parent['cycle_id'] and row['task_id']=='fastapi_9425'
                and row['reward']==0 and row['verification']['resolved'] is False,'Original actual all-zero group identity required')
        require(len(row['segments'])==len(row['density_calls'])==len(row['request_token_counts'])==8,'Original complete eight-call episode required')
        requests=[]
        for call,(density,counts) in enumerate(zip(row['density_calls'],row['request_token_counts'])):
            validate_committed(density)
            result=acting.request_report(density,counts['input_tokens'],fast_prefill_enabled=False)
            require(result['returned_actions']==counts['output_tokens'],'Actual returned action count differs')
            requests.append(dict(call_index=call,**result))
        episode=row['episode'];require(episode['model_calls']==8,'Closed original acting-call count required')
        compactor_requests=[]
        context=Path(row['environment_reset_id'])/'context_requests.jsonl'
        with context.open() as stream:
            for line in stream:
                request=json.loads(line)
                require(request['context_ceiling']==32768 and request['combined_reserved_tokens']<=32768,'Every compactor/acting request must respect combined32K cap')
                if request['request_kind']!='agent':
                    compactor_requests.append({key:request[key] for key in ('request_kind','input_tokens','max_tokens','combined_reserved_tokens')})
        episodes.append(dict(attempt_index=index,seed=row['seed'],reward=row['reward'],
            complete_episode_seconds=row['complete_episode_seconds'],actual_worker_pid=row['actor_identity']['actor_worker_pid'],
            maximum_actual_prompt_tokens=max(c['input_tokens'] for c in row['request_token_counts']),
            maximum_actual_combined_tokens=max(c['input_tokens']+c['output_tokens'] for c in row['request_token_counts']),
            action_tokens=sum(c['output_tokens'] for c in row['request_token_counts']),model_calls=8,
            compaction_events=episode['context_management']['summary_count'],compactor_requests=compactor_requests,
            compactor_input_tokens=episode['context_management']['summary_input_tokens'],
            compactor_output_tokens=episode['context_management']['summary_output_tokens'],
            compactor_seconds=episode['context_management']['summary_seconds'],
            natural_exit=episode['exit'],record_path=str(path),record_sha256=digest))
        reports.append(dict(attempt_index=index,requests=requests,
            useful_inference_matrix_flops=sum(r['useful_inference_matrix_flops'] for r in requests),
            executed_covered_matrix_flops=sum(r['executed_covered_matrix_flops'] for r in requests)))
        rollouts.append({key:row[key] for key in ('task_id','rollout_id','reward','reward_source','segments')})
        del row
    group_sha=sha(worker/'fresh-group.json')
    update=json.loads((worker/'update/learner-result.json').read_text());arithmetic=json.loads((worker/'update/arithmetic-context.json').read_text())
    result=learner.learner_report({'rollouts':rollouts},update,arithmetic,group_sha256=group_sha)
    require(result['status']=='closed_zero_variance_skip' and result['genuine_updates']==0,'Original zero-variance skip and real audit coverage required')
    return dict(schema='baseline32k_small_GRPO_closed_useful_work_v4',created_utc=datetime.now(timezone.utc).isoformat(),
        logical_cycle_id=parent['cycle_id'],episodes=episodes,acting=reports,learner=result,
        useful_acting_matrix_flops=sum(r['useful_inference_matrix_flops'] for r in reports),
        executed_covered_acting_matrix_flops=sum(r['executed_covered_matrix_flops'] for r in reports),
        useful_learner_loss_matrix_flops=0,genuine_updates=0,
        compaction_events=sum(row['compaction_events'] for row in episodes),
        observed_compactor_request_calls=sum(len(row['compactor_requests']) for row in episodes),
        useful_compactor_matrix_flops=None,complete_useful_work_unknown=True,
        whole_cycle_MFU_pct=None,contiguous_600_second_baseline_qualified=False,qualified_complete_cycle=False,
        numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
        source_scope='Closed original parent validated the represented group/density/terminal sources; exact committed metadata is checked again here. Mathematical matrix geometry, not hardware instruction or mixed-precision peak accounting.',
        route_evidence=dict(kv_sharing_fast_prefill=False,basis='Inferred from unchanged source false default and actual admitted argv; no separate runtime flag observation.',
            cache_config_source=str(cache),cache_config_sha256=sha(cache),actual_argv=argv),
        elapsed_scope='Six actual episodes counted once across retained/resumed epochs. Known acting/learner work only: nonzero compactor compute remains unjoined. All old failed-parent/regrade/startup/audit/reload/restore/scheduling costs remain separate; no continuous-cycle MFU inferred.',
        episode_source_sha256=sources,prepared_group_sha256=group_sha,
        source_sha256={str(HERE/name):sha(HERE/name) for name in ('baseline32k-small-grpo-cycle-flops-v1.py','baseline32k-small-grpo-cycle-learner-flops-v1.py',Path(__file__).name)},
        CPU_seconds=time.monotonic()-began,CPU_affinity=[46],GPU_Docker_framework_calls=0,model_payload_reads=0)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--closed-worker',type=Path);parser.add_argument('--output',type=Path);args=parser.parse_args()
    if args.closed_worker:
        require(os.sched_getaffinity(0)=={46} and os.environ.get('CUDA_VISIBLE_DEVICES')=='','Allocated CPU46/empty CUDA required')
        resource.setrlimit(resource.RLIMIT_AS,(512*2**20,512*2**20));signal.alarm(120)
        result=build(args.closed_worker)
        with args.output.open('x') as stream:json.dump(result,stream,indent=2,allow_nan=False);stream.write('\n')
        print(json.dumps(dict(output=str(args.output),sha256=sha(args.output),bytes=args.output.stat().st_size,CPU_seconds=result['CPU_seconds'])))
    else:print('{"default_off":true,"GPU_Docker_framework_calls":0}')
