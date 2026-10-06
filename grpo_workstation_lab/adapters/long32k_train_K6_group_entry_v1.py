"""Six fresh TRAIN trajectories; preserve every failure and raw action, no optimizer."""
import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import FunctionType
ROOT=Path(__file__).resolve().parents[2];LAB=ROOT/'grpo_workstation_lab'
sys.path[:0]=[str(LAB/'adapters'),str(LAB/'orchestration')]
import long32k_summary_episode_entry_v3 as previous
import summary_fidelity_API_projection_v2 as projection
import long32k_train_K6_capture_runner_v1 as capture
import long32k_summary_actor_v2 as actor
import launch_long32k_summary_actor_parent_v2 as actors
ID='LONG32KTRAINK6COLLECT1';UNIT='grpo-lab-long32ktraink6collect1.service'
old=previous.previous.previous.old
load,require,p=previous.load,previous.require,old.p
_evidence=FunctionType(previous.compaction_evidence.__code__,{**previous.__dict__,'projection':projection})
_original=previous.previous.previous
service_gate=FunctionType(_original.service_gate.__code__,{**_original.service_gate.__globals__,'actor':actor})
native_join=FunctionType(_original.native_join.__code__,{**_original.native_join.__globals__,'actor':actor})
join=FunctionType(_original.join.__code__,{**_original.__dict__,'service_gate':service_gate,'native_join':native_join})

class Probe:
    controls=actor.controls
    join=staticmethod(join)


def compaction_evidence(run_dir):
    value=_evidence(run_dir)
    value.update(validation_only_never_optimizer_input=False,
        training_role_eligible_under_evaluation_contract_v2=True,optimizer_admission=False,
        legacy_development_exposure_preserved=True)
    return value


def terminal_group_result(results,wall_seconds):
    require(len(results)==6 and [(x['attempt_index'],x['seed']) for x in results]==list(enumerate(capture.SEEDS)) and
        all(x['status'] in ('complete','timeout','error') for x in results),'All six original attempts remain in denominator')
    return {'kind':'genuine_neutral_TRAIN_K6_collection_v1',
        'status':'six_terminal_attempts_complete_capture' if all(x['status']=='complete' for x in results) else 'six_terminal_attempts_incomplete_capture',
        'task_number':19,'instance_id':'rich_4070','partition':'train','legacy_partition':'development_excluded',
        'episodes':results,'planned_attempts':6,'terminal_attempts':len(results),
        'failure_attempts_including_unresolved':sum(x['status']!='complete' or x['resolved'] is False for x in results),
        'actual_compactions':sum(x.get('actual_compactions',0) for x in results),
        'wall_seconds':wall_seconds,'retry_count':0,'automatic_expansion':False,
        'raw_actor_probabilities_preserved':True,'canonical_matched_policy_qualified':False,
        'optimizer_admission':False,'full_postcompaction_all_action_learner_gate':'pending_actual_strict_replay',
        'learning_gain_or_summary_fidelity_qualified':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--manifest',type=Path,required=True)
    args=parser.parse_args();path=args.manifest.resolve();m=load(path)
    require(path.parent==LAB/'experiments'/ID and m['id']==ID and m['unit']==UNIT and
        m['optimizer_admission'] is False and m['canonical_matched_policy_qualified'] is False,
        'Fresh collection-only TRAIN admission required')
    gate=previous.previous.previous.owner_gate
    FunctionType(gate.__code__,{**gate.__globals__,'UNIT':UNIT})(path.parent)
    old.parent.verify_pins(m['source_sha256'])
    bounds=load(path.parent/'parent_episode_effective_bounds_v1.json')
    require(bounds['process_MemoryMax_bytes']==4294967296 and bounds['Docker_memory_limit_bytes']==8589934592,
        'Actual controller and Docker bounds required')
    rows=m['episodes'];require(len(rows)==6 and [x['seed'] for x in rows]==list(capture.SEEDS) and
        all(x['task_number']==19 and x['instance_id']=='rich_4070' and x['arm']=='base' for x in rows),
        'Exactly six prespecified TRAIN trajectories required')
    contract=load(LAB/'configs/evaluation_contract_v2.json')
    require(any(t['task_number']==19 and t['instance_id']=='rich_4070'
        for cluster in contract['partitions']['train'] for t in cluster['tasks']),'Actual lab TRAIN role required')
    candidate={'actor':load(actors.PACKET)['actor']}
    owner,selected=old._selected_snapshot_native(candidate)
    require(owner==m['original_service_owner'] and selected['workers']==m['workers'],'Original actor changed')
    group=path.parent/'group';old.create_private(group)
    results=[];rollout_ids=set();request_ids=set();identity=None;started=time.monotonic();deadline=started+11200
    for index,row in enumerate(rows):
        run_dir=Path(row['argv'][row['argv'].index('--output-dir')+1])
        require(run_dir==group/('attempt_%02d_seed_%d'%(index,row['seed'])) and not run_dir.exists(),
            'Fresh independently reset attempt required')
        old.create_private(run_dir)
        result={'status':'error','attempt_index':index,'task_number':19,'instance_id':'rich_4070',
            'seed':row['seed'],'failure_counted':True,'output_directory':str(run_dir)}
        try:
            remaining=deadline-time.monotonic();require(remaining>120,'Group deadline reached before attempt')
            service_gate(m)
            code=previous.previous.previous.run_bounded(row['argv'],run_dir,min(1800,remaining-120),
                {**os.environ,**row['required_environment'],'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2','CUDA_VISIBLE_DEVICES':''})
            require(code==0,'Actual attempt failed; preserve controller.log')
            service_gate(m)
            result=previous._validate(row,run_dir,m,Probe)
            result.update(compaction_evidence(run_dir))
            raw=load(run_dir/'result.json')
            now_identity=tuple(raw.get(k) for k in ('snapshot_head','base_commit','grader_version','grader_image_id'))
            require(all(now_identity),'Independent task snapshot and grader provenance missing')
            if identity is None:identity=now_identity
            require(now_identity==identity,'Task state or grader changed across six reset attempts')
            require(result['rollout_id'] not in rollout_ids,'Rollout identity reused');rollout_ids.add(result['rollout_id'])
            ids={x['request_id'] for x in result['actual_HTTP_raw_and_all3PP_joins']}
            require(len(ids)==result['actual_HTTP_requests'] and not ids&request_ids,'Actual request identity reused')
            request_ids.update(ids)
            after,selection=old._selected_snapshot_native(candidate)
            require(after==owner and selection['workers']==selected['workers'],'Actor changed during attempt')
            result.update(status='complete',attempt_index=index,failure_counted=not result['resolved'],
                output_directory=str(run_dir),independent_original_task_reset_verified=True)
        except Exception as error:
            result.update(status='timeout' if isinstance(error,TimeoutError) else 'error',
                error_type=type(error).__name__,error=str(error),failure_counted=True,raw_artifacts_preserved=True)
        finally:
            cleanup=previous.previous.previous.AttemptDockerCleanup()(run_dir)
            p.create(run_dir/'parent_owned_Docker_cleanup_v1.json',cleanup)
            result['Docker_cleanup_verified']=cleanup['reconciled']
        require(result['Docker_cleanup_verified'] is True,'Owned attempt Docker cleanup failed; root must isolate')
        results.append(result);p.create(run_dir/'collection_attempt_result_v1.json',result)
    result=terminal_group_result(results,time.monotonic()-started)
    p.create(path.parent/'result.json',result)
    print(json.dumps({k:result[k] for k in ('status','planned_attempts','terminal_attempts',
        'failure_attempts_including_unresolved','actual_compactions','optimizer_admission')}),flush=True)


if __name__=='__main__':main()
