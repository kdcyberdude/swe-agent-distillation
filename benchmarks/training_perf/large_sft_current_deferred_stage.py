"""Current prepared-weight/root stage proof for deferred runtime-capacity MLPs.

Reuse the independent native stage gradients, all3072 actual-root word checks,
six documents/two passes and original22GiB quota. Debug hashes preclude a
performance claim; this gate does not qualify a model update or useful MFU.
"""
from pathlib import Path

try:
    from . import large_sft_marlin_resident_stage as parent
    from . import large_sft_current_deferred_MLP as deferred
except ImportError:
    import large_sft_marlin_resident_stage as parent
    import large_sft_current_deferred_MLP as deferred


def validate_settings(plan):
    parent.validate_settings(plan)
    assert plan['physical_gpu']==3 and plan['selected_layer_indices']==list(range(21,29))
    proof=parent.quota.reference(plan['runtime_capacity_operation'])
    assert proof['passed'] and proof['all6_32actual_and_all_bits_exact'] and proof['all6_overflows_fail_closed']
    assert proof['capacity_variants_bounded_to_N_only'] and not proof['model_admitted']
    job=parent.worker.base.read(Path(proof['receipt']['path']).parent/'job.json')
    for module in (deferred.runtime,deferred.runtime.parent,deferred.runtime.native):
        path=str(Path(module.__file__).absolute())
        assert plan['source_sha256'][path]==job['source_sha256'][path],'Stage must use the exact GPU-tested codec sources'
    assert plan['native_full_GPU_MLP']==[24,25,26,27,28] and plan['passes']==2
    return plan


def validate_deferred(proof,report):
    assert proof['restored'] and proof['all_groups_and_flags_released']
    assert proof['cache_visits']==proof['finished_cache_visits']==60
    assert proof['native_warm_encodes']==proof['deferred_encodes']==960
    assert proof['overflow_checks']==30 and proof['warm_full_record_word_checks']==7
    assert len(proof['warmed_record_values'])==7 and proof['field_borrows']>=1920
    scopes=0
    for attempt in report['attempts']:
        for document in attempt['documents']:
            for layer in document['execution']['layers']:
                cache=layer['value_cache']
                if not cache['lossless_GPU_MLP']:continue
                row=cache['bounded_lossless_codec'];learning=attempt['attempt']==0
                assert row['native_warm_learning']==learning
                assert row['record_encodes']==row['record_decodes']==32 and row['all_groups_and_flags_released']
                assert row['overflow_checks']==(0 if learning else 1)
                assert row['passed_before_first_decode']==(not learning)
                scopes+=1
    assert scopes==60


def source():
    original=parent.source()
    before='        with anchors.binding(debug=True) as binding:worker.run(plan,args.output)'
    after='''        with anchors.binding(debug=True) as binding:
            with _deferred.binding() as deferred_binding:worker.run(plan,args.output)'''
    before2="    report=worker.base.read(args.output/'result.json');assert report['complete'] and report['passed']"
    after2=before2+"\n    _validate_deferred(deferred_binding,report)\n    report['current_deferred_MLP_binding']=deferred_binding"
    changed=original
    before3='        _failure(torch,args.output,binding,error)'
    after3="        if 'deferred_binding' in locals():binding['current_deferred_MLP_failure']=deferred_binding\n"+before3
    for first,last in [(before,after),(before2,after2),(before3,after3)]:
        assert changed.count(first)==1
        changed=changed.replace(first,last,1)
    assert changed.replace(after3,before3,1).replace(after2,before2,1).replace(after,before,1)==original
    return changed


scope={**parent.main.__globals__,'__file__':__file__,'__doc__':__doc__,
    'validate_settings':validate_settings,'_deferred':deferred,'_validate_deferred':validate_deferred}
exec(compile(source(),__file__+':same_native_stage_word_and_gradient_gates','exec'),scope)
main=scope['main']


if __name__=='__main__':main()
