"""Exact root/native-gradient proof for shifted6/5partial-cache stages.

Keep original GPU0/GPU3 caps and reserve the established32MiB quota margin.
Only closed same-range native controls and the new-device word proof admit
this distinct cache/lifetime case. No model update, timing or MFU credit.
"""
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_root_anchor_additional_stages as parent
    from . import large_sft_shift20_partial_worker as worker
    from . import large_sft_ans_quota_margin_stage_probe as margin
except ImportError:
    import large_sft_root_anchor_additional_stages as parent
    import large_sft_shift20_partial_worker as worker
    import large_sft_ans_quota_margin_stage_probe as margin


def reference(row):
    path=Path(row['path']);assert hashlib.sha256(path.read_bytes()).hexdigest()==row['sha256']
    return json.loads(path.read_text())


def validate_settings(plan):
    worker.validate_plan(plan)
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is True and plan['connections']==8
    assert plan['root_anchor_allocation_stream']=='copy' and plan['ANS_Torch_quota_rounding_margin_bytes']==margin.MARGIN
    operation=reference(plan['ANS_current_device_operation'])
    assert operation['current_device_callback_records_admitted_for_stage_debug']
    assert operation['records_exact']==8 and operation['gate_up_field_reads_exact']==operation['invalid_record_controls_rejected']==48
    assert operation['all_native_callback_bytes_released_and_restored'] and operation['all65536BF16words_exact_on_both_architectures']
    raw=reference(operation['result'])
    assert [row['physical_gpu'] for row in raw['backends']]==[2,1]
    assert all(row['proof']['native_allocator_constructor_policy']=='single_current_device0to5' for row in raw['backends'])
    control=reference(plan['root_anchor_gradient_control'])
    receipt=json.loads((Path(plan['root_anchor_gradient_control']['path']).parent.parent/'receipt.json').read_text())
    assert receipt['exit_code']==0 and not receipt['timed_out']
    assert control['complete'] and control['passed'] and control['shifted_local_layer20_native_control']
    assert control['physical_gpu']==plan['physical_gpu'] and control['selected_layers']==plan['selected_layer_indices']
    assert control['GPU_MLP']==worker.NATIVE[plan['physical_gpu']]
    assert set(control['shifted_stage_CUDA_bootstrap']['environment'].values())=={'8'}
    return plan


def guarded_worker(torch,core,plan):
    memory=core.stage.parent.mixed.memory
    external=sum(i%6==5 for i in plan['selected_layer_indices'])*memory.slots(plan['mixed_case']['page_mapping'])*8*memory.PAGE
    expected=plan['GPU_cap_bytes']-external
    def run(plan,output):
        proof={}
        try:
            with margin.quota(torch,expected) as proof:core.run(plan,output)
        finally:
            path=output/'result.json'
            if path.exists():
                report=core.base.read(path);report['Torch_quota_rounding_margin']=proof;core.base.write(path,report)
    return SimpleNamespace(**{**vars(core),'run':run})


def validate_backend(proof,plan):
    assert proof['ANS_source_binding_restored'] and proof['gate_up_backend_and_host_layout_restored']
    assert proof['direct_gate_up_backend_source_restored'] and proof['current_device_backend_source_restored']
    row=proof['ANS_field_records'];records=384*len(worker.PARTIAL[plan['physical_gpu']])
    assert row['encoded_records']==records and row['decoded_fields']==2*records and row['decode_batches']==records
    assert row['retained_GPU_fields']==['gate','up'] and row['raw_host_field']=='down'
    assert row['discarded_encoded_down_bytes']==0 and not row['transient_three_field_encoder']
    assert row['maximum_pending_owners']<=2 and row['retired_owners']==2*records and row['all_owners_closed']
    assert row['native_allocator_device_policy']=='backend_current_device_only' and row['native_allocator_constructor_policy']=='single_current_device0to5'
    allocator=row['native_device_allocator']
    assert allocator['restored'] and allocator['live_requested_bytes']==0 and allocator['allocation_calls']>0
    assert allocator['device_streams']==[[0,0]]


def source():
    original=parent.source()
    seams=[
        ('import large_sft_cached_stage_memory_probe as worker','import large_sft_shift20_partial_worker as worker'),
        ('import large_sft_root_anchor_copy_stream_cache as anchors','import large_sft_ans_current_device_root_cache as anchors'),
        ('    worker.validate_plan(plan)\n','    worker.validate_plan(plan)\n    worker=_guarded_worker(torch,worker,plan)\n'),
        ('with anchors.binding(debug=True) as binding:worker.run(plan,args.output)',
         'with anchors.binding(plan,debug=True) as binding:worker.run(plan,args.output)'),
        ("    assert binding['restored'] and sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)",
         "    _validate_backend(binding,plan)\n    assert binding['restored'] and sum(r['root_byte_hash_checks'] for r in binding['contexts'])==_root_checks(plan)"),
        ("previous['selected_layers']==report['selected_layers'] and previous['GPU_MLP']==report['GPU_MLP']",
         "previous['selected_layers']==report['selected_layers']\n    assert previous['GPU_MLP']==_NATIVE[plan['physical_gpu']] and report['GPU_MLP']==_PARTIAL[plan['physical_gpu']]")]
    changed=original
    for before,after in seams:
        assert changed.count(before)==1,before
        changed=changed.replace(before,after,1)
    inverse=changed
    for before,after in reversed(seams):inverse=inverse.replace(after,before,1)
    assert inverse==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_guarded_worker':guarded_worker,'_validate_backend':validate_backend,
    '_NATIVE':worker.NATIVE,'_PARTIAL':worker.PARTIAL}
exec(compile(source(),__file__+':same_shifted_native_ops_root_partial_cache_and_quota','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
