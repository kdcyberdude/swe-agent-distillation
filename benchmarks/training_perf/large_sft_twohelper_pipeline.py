"""Bounded host-relay model pilot of two attention helpers on GPUs1/5.

Original six natural documents, native owner forward, LoRA/loss/AVG/clip/Adam,
caps and warm reset remain. Only cache34 moves to host; helper interactions and
cross-architecture endpoint/quality require actual-model evidence.
"""
import argparse
from contextlib import contextmanager
import inspect
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_twohelper_runtime as helper
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_twohelper_runtime as helper

base=parent.base;native=parent.parent
GPU_MLP=tuple(index for index in native.GPU_MLP if index!=34)
assert len(GPU_MLP)==30 and 34 in native.GPU_MLP
schedule=SimpleNamespace(**{**vars(native.schedule),'GPU_MLP':GPU_MLP})


class Overlap(parent.Overlap):
    def __init__(self,torch,dist,*args,**kwargs):
        self.helpers=helper.Coordinator(torch,dist)
        super().__init__(torch,dist,*args,**kwargs)

    def timed(self,phase,document,start,end,operation,*args):
        result=super().timed(phase,document,start,end,operation,*args)
        if self.helpers.rank==4 and phase=='forward' and end==helper.mixed.memory.TOTALS[document]:
            self.helpers.forward_complete(document)
        return result

    def execute(self,scope):
        self.helpers.begin(scope['repetition'])
        result=super().execute(scope)
        proof=self.helpers.finish()
        scope['report'].setdefault('attention_helpers',[]).append(proof)
        return result

    def close(self):
        result=super().close()
        self.helpers.close()
        return result


make_execution=FunctionType(parent.make_execution.__code__,{**parent.make_execution.__globals__,'GPU_MLP':GPU_MLP,
    'training':SimpleNamespace(**{**vars(parent.training),'Overlap':Overlap})},'make_execution')
_worker=FunctionType(parent._worker.__code__,{**parent._worker.__globals__,'_make_execution':make_execution,'schedule':schedule},'rank_main')


@contextmanager
def root_binding(*,debug=False):
    rank=int(os.environ['LOCAL_RANK'])
    with helper.binding(rank):
        with native.anchors.binding(debug=debug) as proof:yield proof
        assert helper.CURRENT is not None and helper.CURRENT.closed
        proof['twohelper_all_epoch_groups_closed']=True
    proof['twohelper_provider_and_release_guards_restored']=helper.CURRENT is None


rank_main=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':_worker,
    'anchors':SimpleNamespace(binding=root_binding)},'rank_main')


def validate_plan(plan):
    previous=native.reference(plan['twohelper_control_plan']);parent.validate_plan(previous)
    changed={'schema','status','job_label','plan_path','artifact_directory','queue_directory','source_sha256',
        'decision','scope','entry_script','readout_script','token_GPU_MLP','twohelper_control_plan',
        'twohelper_control_readout','twohelper_operation_readout','twohelper_policy'}
    assert set(plan)-set(previous)<=changed
    assert all(plan.get(k)==value for k,value in previous.items() if k not in changed),'Preserve original recipe, caps, cost and update loop'
    assert plan['token_GPU_MLP']==list(GPU_MLP) and previous['token_GPU_MLP']==list(native.GPU_MLP)
    assert plan['twohelper_policy']=='GPU4_heads01_to_GPU1_GPU5_whole_KV_preload_before_retire'
    control=native.reference(plan['twohelper_control_readout'])
    assert control['passed'] and control['full_model_memory_admitted_for_this_short_run']
    proof=native.reference(plan['twohelper_operation_readout'])
    assert proof['passed'] and proof['prospective_performance_shortlist_passed']
    assert min(proof['conservative_12_global_docs_saving_seconds'])>=3.0
    assert proof['all_frames_threads_streams_and_model_setup_cache_closed'] and proof['whole_KV_word_echo_scopes']==8
    assert proof['packet_field_word_echo_scopes']==32 and proof['fresh_arithmetic_word_checks']==0
    numerical=native.reference(proof['helper_numerical_proof_reused'])
    assert numerical['passed'] and numerical['native_cached_reference_words_exact_on_both_helpers'] and numerical['whole_gradient_word_check_scopes']==576
    assert Path(plan['queue_directory']).name==Path(plan['artifact_directory']).name==plan['job_label']
    for path,digest in plan['source_sha256'].items():assert base.sha(path)==digest,path
    return {**plan,'_checkpoint_identity_verified':native.diagnostics.verify_checkpoint(plan['checkpoint_identity'])}


def audit_source():
    return helper.single.replace(native.audit_source(),[
        ("statistics.planes(TOKENS[document])*4","statistics.planes(TOKENS[document])*(2 if rank==4 else 4)")])


def native_validator_source():
    return helper.single.replace(inspect.getsource(native.validate_results),[
        ('(cached,local,global_scopes)==(558,900,180)','(cached,local,global_scopes)==(540,900,180)')])


_scope={**native.validate_results.__globals__,'GPU_MLP':GPU_MLP,'schedule':schedule,
    'validate_plan':validate_plan,'audit_source':audit_source}
exec(compile(native_validator_source(),__file__+':unchanged_native_caps_objective_and_lifetimes','exec'),_scope)
_native_validate=_scope['validate_results']
_host_validate=FunctionType(parent.validate_results.__code__,{**parent.validate_results.__globals__,'_validate':_native_validate},'validate_results')


def validate_results(plan,results):
    report=_host_validate(plan,results)
    for rank,result in enumerate(results):
        root=result['root_anchor_binding']
        assert root['twohelper_all_epoch_groups_closed'] and root['twohelper_provider_and_release_guards_restored']
        epochs=result['attention_helpers'];assert len(epochs)==3
        for repetition,epoch in enumerate(epochs):
            assert epoch['epoch']==repetition and epoch['rank']==rank and epoch['closed_before_original_world_collectives']
            if rank==4:
                assert [client['helper'] for client in epoch['clients']]==[1,5]
                for client in epoch['clients']:
                    assert client['requests']==397 and client['progress_worker_closed'] and client['two_outstanding_request_bound']==2
                    assert client['fixed_reply_banks_released'] and client['reply_bank_capacity_bytes']==10*2**20
                    assert client['input_references_cleared_before_network_wait']
                    assert client['reply_bank_main_stream_preserved']
            elif rank in (1,5):
                server=epoch['server']
                assert server['helper']==rank and server['maximum_raw_frames']==4 and server['echoes']==0
                assert server['preload_packets']==12 and server['backward_packets']==384 and len(server['frames'])==12
                assert server['progress_worker_closed'] and server['private_stream_drained_before_world_collective']
                assert {tuple(frame['key']) for frame in server['frames']}=={(repetition,doc,index,helper.wire.HEADS[rank]) for doc in range(6) for index in (41,47)}
                assert sum(frame['recomputed_queries'] for frame in server['frames'])==940
                for frame in server['frames']:
                    assert frame['all_owned_tensor_objects_released'] and frame['allocation_stream_unchanged']
                    assert frame['forward_attention_calls']==0 and not frame['statistics_transferred_from_owner']
                    assert frame['native_query_tile']==256 and not frame['global_allocator_delta_used']
    return {**report,'all_twohelper_epochs_heads_source_documents_and_cleanup_checked':True,
        'extra_statistics_queries_per_update_excluded_from_useful_work':1880,'cache34_raw_host_tradeoff_verified':True}


_readout=FunctionType(native.readout.__code__,{**native.readout.__globals__,'validate_results':validate_results},'readout')


def readout(directory):
    return {**_readout(directory),'schema':'large_sft_twohelper_model_pilot_v1','scope':__doc__,
        'MFU_qualified':False,'training_quality_qualified':False,'sustained600s_qualified':False}


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':
    if '--job-directory' in sys.argv:
        parser=argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--job-directory',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
        args=parser.parse_args();base.write(args.output,readout(args.job_directory.absolute()))
    else:main()
