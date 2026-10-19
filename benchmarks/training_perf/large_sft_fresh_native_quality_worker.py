"""CPU foundation for fresh matched native training and common-native scoring.

Preserve the original six-document FSDP training, checkpoint-first loader,
masked objective, AVG6, clipping and Adam. Only explicit seed, finite stopping,
initial-byte checks, shared adapter/Adam export and final scoring are added.
There is no launch entrypoint or GPU admission in this foundation.
"""
import inspect
try:
    from . import large_sft_run as base
    from . import large_sft_fresh_native_seed as seed
    from . import large_sft_retained_quality as retained
    from . import large_sft_quality as quality
except ImportError:
    import large_sft_run as base
    import large_sft_fresh_native_seed as seed
    import large_sft_retained_quality as retained
    import large_sft_quality as quality

native=base.load(base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py','fresh_native_quality_original')


def initialization(scope):
    plan=scope['plan'];record=plan['matched_initial_adapter_CPU_audit']
    assert base.sha(record['path'])==record['sha256']
    audit=base.read(record['path'])
    assert audit['schema']=='large_sft_matched_initial_adapter_CPU_audit_v1'
    assert audit['parameters']==220 and audit['adapter_elements']==43827200
    assert audit['seed7_all_six_actual_model_initial_adapters_match'] and audit['seed11_CPU_repeated_bytes_exact']
    expected=audit[f"seed{plan['seed']}_CPU_initial_adapter_sha256"]
    assert scope['initial_digest']==expected
    metadata=audit['metadata'];assert base.sha(metadata['path'])==metadata['sha256']
    assert base.read(metadata['path'])['parameter_names']==scope['parameter_names']
    scalar=retained.verify_scalars(scope)
    return dict(seed=plan['seed'],initial_adapter_sha256=expected,CPU_audit=record,
        checkpoint_layer_scalar_sha256=scalar,all220_initial_adapter_bytes_match=True,all60_checkpoint_scalars_match=True)


def bounded_plan(plan):
    assert plan['mode']=='pilot' and plan['attention']=='native' and plan['minimum_seconds']==0
    assert type(plan['seed']) is int and plan['seed'] in (7,11)
    assert type(plan['updates']) is int and plan['updates'] in (2,12,13)
    assert plan['operation']['actual_tokens']==[32140,32101,32212,32142,32078,32157]
    assert plan['operation']['global_target_tokens']==2027 and plan['operation']['learning_rate']==1e-5 and plan['operation']['gradient_clip']==1.
    cost=plan['cost'];assert 0<cost['worker_seconds']<cost['controller_seconds']<=3360
    if plan['updates']==2:assert cost['worker_seconds']<=1200 and cost['controller_seconds']<=1260
    assert cost['host_max_ram_gib']<=192 and cost['allocator_bytes']=={str(rank):22*2**30 for rank in range(6)}
    assert plan['model_export_policy']=='adapters_and_Adam_only_no_frozen_weights'
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    for name in ('matched_initial_adapter_CPU_audit','quality_fixture'):
        record=plan[name];assert plan['source_sha256'][record['path']]==record['sha256']==base.sha(record['path'])
    quality.load_fixture(plan)
    return plan


SEAMS=[
    ("    rank = int(os.environ['LOCAL_RANK'])","    _bounded_plan(plan)\n    rank = int(os.environ['LOCAL_RANK'])"),
    ('    witness = rank_leases(output, plan)','    witness = _check_rank_lease(output, plan)'),
    ('        replicated_init = scheduler.ignored_init(original.init_policy, fully_shard, enabled=True)',
     "        replicated_init = _seeded_initialize(scheduler,original.init_policy,fully_shard,seed=plan['seed'])"),
    ('        initial_digest = adapter_digest()',
     '        initial_digest = adapter_digest()\n        initialization_proof = _initialization(locals())'),
    ('        from training_state import export_training_state','        from large_sft_replicated_state_export import export_training_state'),
    ('            for repetition in range(1000):',"            for repetition in range(plan['updates']+1):"),
    ("rank==0 and repetition>=2 and stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600",
     "rank==0 and repetition==plan['updates']"),
    ("        require(loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds')",
     "        require(loop_start and loop_stop and repetition==plan['updates'],'Exact declared matched native endpoint')"),
    ('        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)',
     '        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)\n        _evaluate_quality(locals())'),
    ('        result.update(original_adapter_sha256=initial_digest,postupdate_adapter_sha256=final_digest)',
     '        result.update(original_adapter_sha256=initial_digest,postupdate_adapter_sha256=final_digest,initialization=initialization_proof)'),
]


def source():
    original=inspect.getsource(native.run);changed=original
    for before,after in SEAMS:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(SEAMS):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


namespace={**vars(native),'_bounded_plan':bounded_plan,'_check_rank_lease':base.check_rank_lease,
    '_seeded_initialize':seed.initialize,'_initialization':initialization,'_evaluate_quality':quality.evaluate}
exec(compile(source(),__file__+':same_native_training_matched_seed_and_endpoint','exec'),namespace)
worker=namespace['run']
