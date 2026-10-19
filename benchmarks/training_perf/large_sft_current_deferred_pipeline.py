"""Native31 host-relay pilot with sealed deferred MLP encoding.

Preserve native arithmetic,31 cache sites, full six documents and original
caps. GPU2 stores only frozen embedding rows used by those documents; GPU5
keeps the full LM head. Numerical/state/performance remain separate gates.
"""
import argparse
from contextlib import contextmanager
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_current_deferred_MLP as deferred
    from . import large_sft_current_deferred_stage as stage_proof
    from . import large_sft_frozen_embedding_rows as rows
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_current_deferred_MLP as deferred
    import large_sft_current_deferred_stage as stage_proof
    import large_sft_frozen_embedding_rows as rows

base=parent.base;native=parent.parent


def make_execution(scope):
    policy=scope['policy'];torch=scope['torch']
    if scope['stage_index']==0:
        assert scope['rank']==2 and tuple(policy.text_model.embed_tokens.weight.shape)==(262144,5376)
        selected=rows.tokens(scope['examples'])
        proof=rows.install(torch,policy.text_model.embed_tokens,policy.lm_head,selected)
        assert proof['measured_requested_byte_decrease_after_CUDA_join']==proof['freed_logical_bytes']
        assert proof['selected_scaled_embedding_words_exact']==len(selected)*5376
        scope['report']['frozen_input_embedding_rows']=proof
        torch.cuda.empty_cache()
    elif scope['stage_index']==5:
        assert scope['rank']==5 and policy.lm_head.weight is policy.text_model.embed_tokens.weight
        assert tuple(policy.lm_head.weight.shape)==(262144,5376) and not policy.lm_head.weight.requires_grad
        scope['report']['full_tied_LM_head_shape']=[262144,5376]
    return parent.make_execution(scope)


_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution},'rank_main')


@contextmanager
def root_binding(*,debug=False):
    with native.anchors.binding(debug=debug) as proof:
        with deferred.binding() as codec:yield proof
        proof['current_deferred_MLP']=codec


rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker,
    'anchors':SimpleNamespace(binding=root_binding)},'rank_main')


def validate_plan(plan):
    previous=native.reference(plan['current_deferred_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','current_deferred_control_plan',
        'current_deferred_control_readout','current_deferred_stage_result','current_deferred_embedding_result','current_deferred_policy'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==value for k,value in previous.items() if k not in changed),'Preserve native31 recipe, caps and update loop'
    assert plan['token_GPU_MLP']==list(native.GPU_MLP) and len(native.GPU_MLP)==31
    assert plan['current_deferred_policy']=='native31_runtime_capacity_seal_before_field_borrow_with_exact_frozen_input_rows'
    control=native.reference(plan['current_deferred_control_readout'])
    assert control['passed'] and control['all_host_relay_lifecycle_and_buffer_bounds_exact']
    embedding=native.reference(plan['current_deferred_embedding_result'])
    assert embedding['passed'] and embedding['physical_gpu']==2
    assert embedding['checkpoint']['stat']==plan['checkpoint_identity']['stat']
    assert embedding['checkpoint']['header_sha256']==plan['checkpoint_identity']['header_sha256']
    row=embedding['frozen_rows']
    assert row['original_vocab']==262144 and row['hidden']==5376 and row['selected_rows']==4531
    assert row['selected_scaled_embedding_words_exact']==4531*5376 and row['original_parameter_object_released']
    assert row['measured_requested_byte_decrease_after_CUDA_join']==row['freed_logical_bytes']>0
    path=str(Path(rows.__file__).absolute())
    assert plan['source_sha256'][path]==embedding['source_sha256'][path],'Use the exact GPU-tested embedding storage'
    closure=base.read(Path(plan['current_deferred_embedding_result']['path']).parent.parent/'receipt.json')
    assert closure['exit_code']==0 and not closure['timed_out']
    result=native.reference(plan['current_deferred_stage_result'])
    assert result['complete'] and result['passed'] and result['physical_gpu']==3
    assert result['selected_layers']==list(range(21,29)) and result['GPU_MLP']==[24,25,26,27,28]
    assert result['peak_Torch_reserved_plus_external_bytes']<=22*2**30 and result['all_external_KV_released']
    assert result['immutable_setup_cache']['closed'] and result['owned_methods_restored']
    assert result['Torch_quota_rounding_margin']['source_restored'] and result['Torch_quota_rounding_margin']['margin_bytes']==32*2**20
    roots=result['root_anchor_binding'];assert roots['restored']
    assert sum(row['root_byte_hash_checks'] for row in roots['contexts'])==3072
    assert all(row['stored_forward_root_hashes']==row['root_byte_hash_checks'] and row['all_owners_closed'] for row in roots['contexts'])
    assert len(result['root_anchor_gradient_checks'])==360 and all(row['all_words_exact'] for row in result['root_anchor_gradient_checks'])
    stage_proof.validate_deferred(result['current_deferred_MLP_binding'],result)
    directory=Path(plan['current_deferred_stage_result']['path']).parent.parent
    receipt=base.read(directory/'receipt.json');job=base.read(directory/'job.json')
    assert receipt['exit_code']==0 and not receipt['timed_out'] and job['command'][1]==str(Path(stage_proof.__file__).absolute())
    for module in (deferred,deferred.runtime,deferred.runtime.parent,deferred.runtime.native,deferred.roots):
        path=str(Path(module.__file__).absolute())
        assert plan['source_sha256'][path]==result['source_sha256'][path],'Use the exact stage-tested encoder and root sources'
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    assert Path(plan['queue_directory']).name==Path(plan['artifact_directory']).name==plan['job_label']
    return {**plan,'_checkpoint_identity_verified':native.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


_native_validate=FunctionType(native.validate_results.__code__,{**native.validate_results.__globals__,'validate_plan':validate_plan},'validate_results')
_host_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_native_validate},'validate_results')


def validate_results(plan,results):
    report=_host_validate(plan,results);visits=checks=0
    for rank,result in enumerate(results):
        count=sum(first<=index<last for gpu,first,last in native.STAGES if gpu==rank for index in native.GPU_MLP)
        proof=result['root_anchor_binding']['current_deferred_MLP']
        assert proof['restored'] and proof['all_groups_and_flags_released']
        assert proof['cache_visits']==proof['finished_cache_visits']==count*18
        assert proof['native_warm_encodes']==count*6*32 and proof['deferred_encodes']==count*12*32
        assert proof['overflow_checks']==count*12 and proof['warm_full_record_word_checks']==7
        assert len(proof['warmed_record_values'])==7
        for epoch in result['rows']:
            for document in epoch['documents']:
                for layer in document['execution']['layers']:
                    cache=layer['value_cache']
                    if not cache['lossless_GPU_MLP']:continue
                    row=cache['bounded_lossless_codec'];learning=epoch['repetition']==0
                    assert row['native_warm_learning']==learning and row['record_encodes']==row['record_decodes']==32
                    assert row['overflow_checks']==(0 if learning else 1) and row['passed_before_first_decode']==(not learning)
                    assert row['all_groups_and_flags_released'];visits+=1
        checks+=proof['overflow_checks']
    embedding=results[2]['frozen_input_embedding_rows']
    fixture=base.read(plan['inputs']);selected=rows.tokens(fixture['examples'])
    assert embedding['original_vocab']==262144 and embedding['hidden']==5376 and embedding['selected_rows']==len(selected)
    assert embedding['selected_scaled_embedding_words_exact']==len(selected)*5376 and embedding['original_parameter_object_released']
    assert embedding['measured_requested_byte_decrease_after_CUDA_join']==embedding['freed_logical_bytes']>0
    assert not embedding['training_objective_or_arithmetic_changed'] and results[5]['full_tied_LM_head_shape']==[262144,5376]
    assert visits==558 and checks==372
    return {**report,'all_current_deferred_record_scopes_checked':visits,'measured_overflow_groups_checked':checks,
        'exact_frozen_input_embedding_and_full_LM_head_verified':True}


_readout=FunctionType(native.readout.__code__,{**native.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_current_deferred_MLP_model_pilot_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False,'sustained600s_qualified':False}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
