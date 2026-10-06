"""One bounded genuine base validation episode; saved native joins, no optimizer."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType

R=Path(__file__).resolve().parents[2];G=R/'grpo_workstation_lab'
sys.path[:0]=[str(G/'orchestration'),str(G/'adapters'),str(R/'benchmarks')]
import launch_postupdate27_parallel_parent_v1 as old
import launch_long32k_summary_actor_parent_v1 as actors
import long32k_summary_actor_v1 as actor
import postupdate27_sync_probe_v2 as frozen_probe
import postupdate27_pair_entry_v1 as frozen_pair
from real5_matched_cast_group_entry_v1 import owner_gate
from group_rollout_real5_v1 import run_bounded
from real5_cleanup_v1 import AttemptDockerCleanup
from resum_context import summary_evidence_error
from prepare_qat_rollouts import segments_from_capture

ID='LONG32KSUMMARYEPISODE1';UNIT='grpo-lab-long32ksummaryepisode1.service'
require,load,p=old.require,old.load,old.p
_probe_globals={**frozen_probe.__dict__,'actor':actor}
service_gate=FunctionType(frozen_probe.service_gate.__code__,_probe_globals)
native_join=FunctionType(frozen_probe.join.__code__,_probe_globals)
# Only the predeclared real step bound changes; all original raw capture checks remain.
require(frozen_pair.validate_episode.__code__.co_consts.count(24)==1,'Frozen step bound shape changed')
_validate=FunctionType(frozen_pair.validate_episode.__code__.replace(co_consts=tuple(
    64 if value==24 else value for value in frozen_pair.validate_episode.__code__.co_consts)),
    frozen_pair.__dict__)


def join(manifest,body,response):
    deadline=time.monotonic()+10
    while True:
        service_gate(manifest)
        try:return native_join(manifest,body,response)
        except (FileNotFoundError,json.JSONDecodeError):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise
            time.sleep(min(.05,remaining))


class Probe:
    controls=actor.controls
    join=staticmethod(join)


def compaction_evidence(run_dir):
    def rows(name):
        path=run_dir/name
        return [] if not path.exists() else frozen_pair.jsonl(path)
    requests=rows('context_requests.jsonl');events=rows('context_events.jsonl')
    complete=[x for x in events if x.get('event')=='compaction'];proofs=[]
    for event in complete:
        require(event.get('mode')=='incremental','Exact32k all-source incremental compaction required')
        matching=[x for x in requests if x.get('kind')=='summary_chunk' and x.get('request_kind')=='summary_chunk'
            and x.get('source_sha256')==event['source_sha256']]
        chunks=sorted(matching,key=lambda x:x['chunk_index']);cursor=0;text=''
        require(len(chunks)==event['chunks']>0,'Actual accepted summary chunks missing')
        for index,chunk in enumerate(chunks):
            require(chunk['chunk_index']==index and chunk['chunk_start']==cursor
                and chunk['chunk_end']-cursor==len(chunk['chunk_text'])
                and hashlib.sha256(chunk['chunk_text'].encode()).hexdigest()==chunk['chunk_sha256'],
                'Actual source chunk coverage changed')
            require(len(chunk['input_token_ids'])==chunk['input_tokens']
                and chunk['input_tokens']+chunk['max_tokens']<=32768,'Actual compactor token bound differs')
            cursor=chunk['chunk_end'];text+=chunk['chunk_text']
        require(cursor==event['source_chars'] and hashlib.sha256(text.encode()).hexdigest()==event['source_sha256'],
            'Actual all-source compaction input differs')
        originals=json.loads(text);entries=[x['message'] for x in originals]
        require([x['source_message_index'] for x in originals]==list(range(event['source_begin'],event['source_end'])),
            'Actual source message coverage differs')
        failure=summary_evidence_error(event['summary'],entries)
        require(failure is None,'Actual frozen summary timeout evidence failed: '+str(failure))
        nonzero_tools=[x for x in entries if x.get('role')=='tool' and not str(x.get('content','')).lstrip().startswith('<returncode>0</returncode>')]
        proofs.append({'source_begin':event['source_begin'],'source_end':event['source_end'],
            'source_sha256':event['source_sha256'],'source_chars':cursor,'chunks':len(chunks),
            'observed_nonzero_tool_results':len(nonzero_tools),'frozen_timeout_evidence_guard_passed':True,
            'full_semantic_fidelity_qualified':False})
    learning=rows('training_calls.jsonl')
    actual=load(run_dir/'result.json'); details={}
    require(all(x.get('training_eligible') is True for x in learning),'Exact actual sampled actions required')
    segments=segments_from_capture(requests,learning,events,actual['policy_checkpoint'],
        task_id=actual['instance_id'],rollout_id=actual['rollout_id'],
        summary_checkpoint=actual['policy_checkpoint'],input_cap=32768,output_cap=2048,
        context=32768,detail_out=details,trajectory_messages=load(run_dir/'trajectory.json')['messages'])
    return {'actual_compactions':len(complete),'all_source_compaction_input_proofs':proofs,
        'agent_learning_calls':len(learning),'raw_frozen_compactor_calls':len(rows('frozen_compactor_raw_calls.jsonl')),
        'captured_resum_segment_indices':sorted(set(x['resum_segment_index'] for x in segments)),
        'original_trajectory_and_committed_summary_reaches_next_agent_verified':True,
        'validation_only_never_optimizer_input':True,
        'strict_postcompaction_all_action_learner_gate':'pending_actual_factory25_replay',
        'quality_or_learning_gain_claim':False,'canonical_matched_policy_qualified':False}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--manifest',type=Path,required=True);args=ap.parse_args()
    path=args.manifest.resolve();m=load(path)
    require(path.parent==G/'experiments'/ID and m['id']==ID and m['unit']==UNIT
        and m['optimizer_admission'] is False and m['canonical_matched_policy_qualified'] is False,'Fresh base-only episode admission required')
    FunctionType(owner_gate.__code__,{**owner_gate.__globals__,'UNIT':UNIT})(path.parent)
    old.parent.verify_pins(m['source_sha256'])
    bounds=load(path.parent/'parent_episode_effective_bounds_v1.json')
    require(bounds['process_MemoryMax_bytes']==4294967296 and bounds['Docker_memory_limit_bytes']==8589934592,
        'Actual process and Docker bounds required')
    c=load(actors.PACKET)['actor'];candidate={'actor':c}
    owner,selected=old._selected_snapshot_native(candidate)
    require(owner==m['original_service_owner'] and selected['workers']==m['workers'],'Original selected actor changed')
    row=m['episode'];run_dir=Path(row['argv'][row['argv'].index('--output-dir')+1])
    require(run_dir==path.parent/'base/attempt_00_seed_2026100302' and not run_dir.exists(),'Create-only exact attempt required')
    old.create_private(run_dir.parent);old.create_private(run_dir)
    result=None
    try:
        code=run_bounded(row['argv'],run_dir,1800,{**os.environ,**row['required_environment'],
            'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':''})
        require(code==0,'Episode failed; retain raw captures and inspect controller.log')
        service_gate(m)
        result=_validate(row,run_dir,m,Probe)
        result.update(compaction_evidence(run_dir))
        after_owner,after_selected=old._selected_snapshot_native(candidate)
        require(after_owner==owner and after_selected['workers']==selected['workers'],'Original actor changed during episode')
        result['original_actor_owner']=owner;result['status']='base_validation_episode_actual_capture_complete'
    finally:
        cleanup=AttemptDockerCleanup()(run_dir)
        p.create(run_dir/'parent_owned_Docker_cleanup_v1.json',cleanup)
    result['Docker_cleanup_verified']=cleanup['reconciled']
    p.create(path.parent/'result.json',result)
    print(json.dumps({k:result[k] for k in ('status','task_number','instance_id','actual_compactions',
        'agent_learning_calls','raw_frozen_compactor_calls','canonical_matched_policy_qualified')}),flush=True)


if __name__=='__main__':main()
