def controller(output):
    plan=admission(AP)
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import LAB,sample
    from energy import BoardEnergy
    uuids=os.environ.get('CUDA_VISIBLE_DEVICES','').split(',');cores=set(os.sched_getaffinity(0))
    require(uuids==plan['GPU_UUIDs']==list(lifetime.UUIDS) and len(cores)==24,'Exact original cached6 physical allocation')
    descriptors=lifetime.inherited_leases(LAB,uuids);outer=output.parent
    require(outer==ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/plan['job_label'] and output.name=='worker','Actual atomic queued pair output')
    wait_started=time.monotonic()
    while not (outer/'launch.json').exists() and time.monotonic()-wait_started<3:time.sleep(.02)
    launch=read(outer/'launch.json');job=read(outer/'job.json')
    expected=[str(ROOT/'benchmarks/.venv/bin/python'),str(Path(__file__).resolve()),'--run','--plan',str(AP),'--output',str(output)]
    require(launch['pid']==os.getpid() and launch['command']==expected and sha(outer/'job.json')==launch['job_sha256']
            and job['source_sha256']==launch['source_sha256']=={**plan['source_sha256'],str(AP):sha(AP)},'Actual queued controller source/argv')
    require(job['kind']=='diagnostic' and job['diagnostic_timing'] is True and job['gpus']==list(range(6))
            and job['cpu_threads']==24 and job['worker_threads']==4 and job['max_ram_gib']==180
            and job['timeout_seconds']==plan['budget']['queue_seconds'] and job['max_gpu_memory_mib']==plan['budget']['GPU_memory_MiB'],
            'Exact exclusive comparison and inherited original resource limits')
    snapshot=sample(LAB)
    require(not snapshot['active_lab_jobs'] and all(all(p['type']=='G' for p in snapshot['gpus'][i]['owners']) for i in range(6)),
            'No foreign compute owners; existing graphics retained')
    baseline={i:snapshot['gpus'][i]['memory_mib'] for i in range(6)}
    output.mkdir(exist_ok=False);write(output/'executed-plan.json',plan)
    process,active,config=None,None,None;began=time.monotonic();results=[];peak_rss=0;peak_board={i:0 for i in range(6)}
    board=BoardEnergy(uuids);controller_pid=os.getpid()
    signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(InterruptedError('Atomic cached6 pair interrupted')))
    signal.signal(signal.SIGINT,lambda *_:(_ for _ in ()).throw(InterruptedError('Atomic cached6 pair interrupted')))
    try:
        for mode in ('candidate',):
            active=output/mode;active.mkdir();conditioning=condition_checkpoint(plan)
            write(active/'checkpoint-conditioning.json',conditioning)
            config={'token':secrets.token_hex(24),'mode':mode,'uuids':uuids,'outer_plan_sha256':sha(AP),'outer_job':str(outer)}
            write(active/'config.json',config)
            command=[str(ROOT/'benchmarks/.venv/bin/torchrun'),'--standalone','--nproc-per-node=6','--',
                     str(HERE/'sft31-astra-current-attention-graph-training-resume-20261011-worker-v4.py'),'--run','--plan',str(AP),
                     '--mode',mode,'--output',str(active)]
            start=time.monotonic();energy_start=board.snapshot();started=datetime.now(timezone.utc).isoformat()
            with (active/'launcher.log').open('x') as log:
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,pass_fds=tuple(descriptors.values()),
                                         start_new_session=True,preexec_fn=lambda:lifetime.child_caps(cores,controller_pid))
                write(active/'launch.json',{'started_utc':started,'pid':process.pid,'command':command,
                      'boot_id':Path('/proc/sys/kernel/random/boot_id').read_text().strip(),'controller_pid':os.getpid(),
                      'outer_plan_sha256':sha(AP),'cores':sorted(cores),'uuids':uuids})
                while process.poll() is None:
                    require(time.monotonic()-start<=plan['budget']['child_seconds'] and time.monotonic()-began<=plan['budget']['controller_seconds'],'Original child and atomic pair deadlines')
                    pids={process.pid}
                    for f in active.glob('rank*.boot.json'):
                        boot=read(f)
                        if boot['token']==config['token'] and lifetime.descendant(boot['pid'],process.pid):pids.add(boot['pid'])
                    rss=lifetime.process_usage(os.getpid(),cores)[0]+sum(lifetime.process_usage(pid,cores)[0] for pid in pids)
                    peak_rss=max(peak_rss,rss);require(rss<=180*2**30,'Update1 total180GiB RSS bound including detached rank sessions')
                    current=sample(LAB);require(not current['active_lab_jobs'],'Foreign lab operation during comparison')
                    for i in range(6):
                        g=current['gpus'][i];require(all(p['type']=='G' or p['pid'] in pids for p in g['owners']),'Foreign compute owner during matched pair')
                        peak_board[i]=max(peak_board[i],g['memory_mib']-baseline[i])
                        require(peak_board[i]<=plan['budget']['GPU_memory_MiB'][str(i)],'Original per-GPU NVML increment cap')
                    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=1*2**30,'Bounded1GiB retained update1 artifacts')
                    time.sleep(1)
            lifetime.stop_rank_groups(active,config,process.pid)
            ended=datetime.now(timezone.utc).isoformat();energy=board.interval(energy_start,board.snapshot())
            receipt={'mode':mode,'started_utc':started,'finished_utc':ended,'exit_code':process.returncode,
                     'whole_child_wall_seconds':time.monotonic()-start,'checkpoint_conditioning':conditioning,
                     'complete_child_board_energy':energy,'energy_scope':'All six selected boards during child launch-to-exit/cleanup; includes existing graphics/idle, excludes CPU/RAM/PSU and checkpoint conditioning.',
                     'command':command,'plan_SHA256':sha(AP),'source_snapshot_scope':'Immutable queue archive is shared by both arms'}
            write(active/'receipt.json',receipt);results.append(receipt)
            require(process.returncode==0,'Original update1 child failed: '+mode)
            require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file())<=1*2**30,'Bounded1GiB final update1 artifacts')
            require(all((active/f'packed-retention-rank{i}.json').exists() for i in range(6))
                    and not (active/'quality.json').exists() and all((active/f'rank{i}.graph.json').exists() for i in range(6)),'Original complete cached6 trajectory/export outputs; no duplicate heldout evaluation')
            scope_rows = [read(active / f"centered-attention-update1-backward-rank{rank}.json") for rank in range(6)]
            actual_updates_passes = scope_rows[0]["training_updates_expected"] + 1
            require(all(row["completed_update1_export"] and row["all_owned_class_and_flags_restored"]
                and not row["primary_failure_retained"] and not row["cleanup_errors"]
                and len(row["manual_attention_scopes"]) == 1
                and row["manual_attention_scopes"][0]["completed"]
                and row["manual_attention_scopes"][0]["regions_restored"] == 180 * actual_updates_passes
                and row["manual_attention_scopes"][0]["manual_mm_ledger"]["BF16_input_mm"] == 32160 * actual_updates_passes
                and not row["manual_attention_scopes"][0]["secondary_errors"]
                and row["manual_attention_scopes"][0]["registry_restored"]
                and row["manual_attention_scopes"][0]["native_class_unchanged"] for row in scope_rows),
                "Actual allsix NEW manual240FW/120VJP/360restores/64320mm and registry cleanup")

        verify_combined(active, plan)

        write(output/'result.json',{'status':'LOCAL_ATTENTION_GRAPH_REVERSE_ADAM1_COMPLETED_ALL_QUALIFICATION_HELD',
              'arm_receipts':results,'order':['candidate'],'checkpoint_residency_verified':True,
              'controller_seconds':time.monotonic()-began,'peak_tree_RSS_bytes':peak_rss,'peak_board_increment_MiB':peak_board,
              'original_first_productive_update':False,'productive_Adam_updates':actual_updates_passes - 1,'warmup_reset_preserved':True,'GPU_accumulation_candidate':False,'centered_BF16_attention_candidate':True,'common_attention_forward_changed':True,'original_final_CPU_casts_preserved':False,'GPU_activation_storage':True,'layer_sharded_raw_storage':True,'inner_MLP_checkpoint_bypassed':True,'forward_P2P_prefetch':True,'generic_fused_pack_attention':True,'combined_P2P_fused_pack':True,'both_row_only_initializer':True,'FSDP_owner_optimization':True,'CPU_layout_reuse_control_only':False,'grouped_forward_reuse_candidate':True,'raw_resident_candidate_only':True,'training_quality_qualified':False,
              'performance_promotion':False,'numerical_capture_only':True,'capture_timing_excluded_from_performance':True,'physics_ceiling':False,
              'limits':'One centered BF16 common-forward/VJP learner retains410 sharded raw owners and grouped reuse. Original warmup/reset/batch0/220LoRA/BF16 linearVJP/globalclip/Adam1 and outer/qv/norm checkpoint replay are preserved; only the inner MLP checkpoint is bypassed. Manual deterministic BF16 products/F32 outputs restore externalFalse5; new240FW/120VJP counts replace old SDPA strict scopes. Six-way raw byte shards plus two bounded forward-prefetch slots and generic fused packing, GPU activations and CPU24/math4 form a new correctness/fit cohort. No observers or native rerun. All retained absolute accuracy holds remain; update1 state diagnostics cannot promote numerical, pilot, complete-training performance, sustained use or hardware limits.'})
    finally:
        if process is not None:
            if active and config:lifetime.stop_rank_groups(active,config,process.pid)
            lifetime.stop(process)
