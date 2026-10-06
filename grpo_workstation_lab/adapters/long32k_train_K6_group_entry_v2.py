"""Full1800s launched attempts,12500s controller budget; unchanged raw TRAIN gates."""
import long32k_train_K6_group_entry_v1 as frozen
globals().update({name:value for name,value in frozen.__dict__.items() if not name.startswith('__')})


def run_fixed_attempt(argv,run_dir,timeout,environment):
    require(timeout==1800,'Every launched attempt receives the prespecified1800-second cap')
    p.create(run_dir/'collection_effective_attempt_bound_v2.json',{
        'configured_runner_timeout_seconds':1800,'effective_runner_timeout_seconds':1800,
        'termination_grace_max_seconds':20,'cleanup_max_seconds':120,
        'controller_deadline_seconds':12500,'group_RuntimeMax_seconds':12600,
        'partial_attempt_due_to_group_budget_permitted':False})
    started=time.monotonic()
    try:return frozen._original.run_bounded(argv,run_dir,timeout,environment)
    finally:p.create(run_dir/'collection_actual_runner_wall_v2.json',{
        'actual_runner_wall_seconds':time.monotonic()-started,'effective_runner_timeout_seconds':1800})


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
    results=[];rollout_ids=set();request_ids=set();identity=None;started=time.monotonic();deadline=started+12500
    for index,row in enumerate(rows):
        run_dir=Path(row['argv'][row['argv'].index('--output-dir')+1])
        require(run_dir==group/('attempt_%02d_seed_%d'%(index,row['seed'])) and not run_dir.exists(),
            'Fresh independently reset attempt required')
        old.create_private(run_dir)
        result={'status':'error','attempt_index':index,'task_number':19,'instance_id':'rich_4070',
            'seed':row['seed'],'failure_counted':True,'output_directory':str(run_dir)}
        try:
            remaining=deadline-time.monotonic();require(remaining>=1940,'notstarted_due_group_budget: full1800s plus cleanup120 and termination20 required')
            service_gate(m)
            code=run_fixed_attempt(row['argv'],run_dir,1800,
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
        cap_path=run_dir/'collection_effective_attempt_bound_v2.json';wall_path=run_dir/'collection_actual_runner_wall_v2.json'
        result['effective_runner_timeout_seconds']=1800 if cap_path.exists() else 0
        result['not_started_due_group_budget']='notstarted_due_group_budget' in result.get('error','')
        result['actual_runner_wall_seconds']=load(wall_path)['actual_runner_wall_seconds'] if wall_path.exists() else None
        results.append(result);p.create(run_dir/'collection_attempt_result_v1.json',result)
    result=terminal_group_result(results,time.monotonic()-started)
    p.create(path.parent/'result.json',result)
    print(json.dumps({k:result[k] for k in ('status','planned_attempts','terminal_attempts',
        'failure_attempts_including_unresolved','actual_compactions','optimizer_admission')}),flush=True)


if __name__=='__main__':main()
