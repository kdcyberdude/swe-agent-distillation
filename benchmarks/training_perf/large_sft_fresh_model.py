"""Fresh two-update model fit/profile; original Torch VJPs, range-local forward.

No inherited deleted-run admissions. This is a provisional execution screen,
not fresh global arithmetic, sustained MFU or training-quality qualification.
"""
from contextlib import contextmanager
import ast
import inspect
import math
import os
from pathlib import Path
import sys
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_host_relay_pipeline as parent
    from . import large_sft_local_range_binding as local
    from . import large_sft_qualified_trajectory_pipeline as protocol
except ImportError:
    import large_sft_host_relay_pipeline as parent
    import large_sft_local_range_binding as local
    import large_sft_qualified_trajectory_pipeline as protocol

base=parent.base
resident=parent.parent.resident


class NativeCache(resident.Cache):
    def matmul(self,torch,incoming,weight,spec):
        self.stats['native_calls']+=1
        return incoming.matmul(weight)


original=resident.core_binding.__wrapped__
WEIGHT_BEFORE="    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and proof['all_decode_cost_gates_passed']"
WEIGHT_AFTER=("    assert proof['native_CUDA_repack_and_BF16_word_semantics_passed'] and proof['complete']\n"
    "    assert not proof['all_decode_cost_gates_passed'] and not proof['passed']  # Retain the failed standalone cost gate.")


def weight_source():
    source=inspect.getsource(original);assert source.count(WEIGHT_BEFORE)==1
    changed=source.replace(WEIGHT_BEFORE,WEIGHT_AFTER,1)
    assert changed.replace(WEIGHT_AFTER,WEIGHT_BEFORE,1)==source
    return changed


weight_scope={**original.__globals__,'Cache':NativeCache}
exec(compile(weight_source(),__file__+':same_weight_lifetimes_cost_failure_visible','exec'),weight_scope)
native_binding=weight_scope['binding']


def numerical_weight_operation(operation):
    proof=reference(operation);tested=proof['tested_decoder_source']
    assert Path(tested['path']).resolve()==Path(resident.decoder.__file__).resolve()
    assert base.sha(tested['path'])==tested['sha256']
    assert proof['complete'] and proof['native_CUDA_repack_and_BF16_word_semantics_passed']
    assert not proof['passed'] and not proof['all_decode_cost_gates_passed']
    return proof


@contextmanager
def weights(*args,operation,**kwargs):
    numerical_weight_operation(operation)
    with native_binding(*args,operation=operation,**kwargs) as cache:yield cache


def reference(record):
    assert base.sha(record['path'])==record['sha256']
    return base.read(record['path'])


def validate_allocator(plan):
    hook=parent._worker.__globals__['_record_allocator']
    assert plan['allocator_configuration']==hook.__globals__['canary'].CONFIG
    version=base.ROOT/'benchmarks/.venv/lib/python3.12/site-packages/torch/version.py'
    tree=ast.parse(version.read_text())
    commits=[ast.literal_eval(node.value) for node in tree.body if isinstance(node,ast.Assign)
        and any(isinstance(target,ast.Name) and target.id=='git_version' for target in node.targets)]
    assert len(commits)==1 and plan['expandable_allocator_torch_commit']==commits[0]


def validate_plan(plan):
    base.validate_plan(plan)
    validate_allocator(plan)
    assert plan['fresh_model_profile'] is True and plan['selective_fast_VJP'] is False
    assert plan['mode']=='pilot' and plan['updates']==2 and plan['minimum_seconds']==0
    assert plan['token_stages']==[list(row) for row in parent.parent.STAGES]
    assert plan['token_GPU_MLP']==list(parent.parent.GPU_MLP)
    assert plan['cost']==dict(worker_seconds=720,controller_seconds=780,host_max_ram_gib=164)
    assert plan['expected_checkpoint_layer_scalar_sha256']=='995836889d863ebc75fdbbceb759b611aeadc9e3799a72c6a5b29015719fe180'
    assert plan['first_gradient_reference']==2.2446584701538086
    assert plan['trajectory_diagnostics_only'] and plan['norm_native_reductions'] is False
    assert plan['root_anchor_stride']==3 and plan['root_hash_debug'] is False
    assert plan['root_anchor_allocation_stream']=='copy' and plan['Torch_quota_rounding_margin_bytes']==parent.parent.MARGIN
    assert plan['host_relay_policy']==parent.wire.POLICY
    assert plan['canonical_replicated_endpoint_export'] and plan['diagnostic_worker_version']==2
    assert plan['model_export_policy']=='adapters_and_Adam_only_no_frozen_weights'
    assert Path(plan['artifact_directory']).name==Path(plan['queue_directory']).name==plan['job_label']
    assert Path(plan['queue_directory']).parent.name=='jobs'
    assert plan['effective_allocator_caps_bytes']=={str(r):(28 if r in (0,1,5) else 22)*2**30 for r in range(6)}
    evidence=reference(plan['fresh_fixture']);assert plan['inputs']==plan['fresh_fixture']['path']
    assert [len(e['input_ids']) for e in evidence['examples']]==plan['operation']['actual_tokens']
    assert evidence['global_target_tokens']==sum(len(e['input_ids'])-e['loss_start'] for e in evidence['examples'])==2027
    operation=reference(plan['fresh_local_operation']);decoder=reference(plan['fresh_local_decoders'])
    assert operation['complete'] and operation['complete_physical_GPUs']==[3,0]
    assert decoder['complete'] and decoder['passed'] and decoder['decoder_only'] and not decoder['actual_wire_qualified']
    transport=reference(plan['fresh_transport'])
    assert transport['complete'] and transport['passed'] and transport['all_six_ranks_two_pass_memory_and_packet_words_exact']
    assert transport['all_resources_and_workers_closed'] and transport['all_actual_buffers_expandable']
    assert transport['original_default_NCCL_world_preserved'] and transport['host_relay_policy']==plan['host_relay_policy']
    assert transport['compiled_program']==plan['overlap_wire_programs']==plan['six_document_planning']
    assert plan['prepared_weight_cost_failure_retained_for_model_profile'] is True
    numerical_weight_operation(plan['marlin_native_decode_operation'])
    decision=reference(plan['quality_qualification_user_decision'])
    assert decision['user_answer']==protocol.ANSWER
    assert decision['prospective_policy']==dict.fromkeys(protocol.POLICY_KEYS,True)
    for name,digest in plan['source_sha256'].items():assert base.sha(name)==digest,name
    parent.parent.parent.programs(plan)
    checked=parent.parent.diagnostics.verify_checkpoint(plan['checkpoint_identity'])
    return {**plan,'_checkpoint_identity_verified':checked}


def trajectory(scope):
    norm=scope['norm'];reference=scope['reference']
    assert math.isfinite(norm) and norm>0
    record=dict(repetition=scope['repetition'],actual_norm=norm,reference_norm=reference,diagnostic_only=True)
    if reference is not None:
        record.update(relative_error=abs(norm-reference)/reference,original_limit=.05,
            original_gate_passed=abs(norm-reference)/reference<=.05)
    else:record['reference_scope']='Native step2 raw trajectory retired; no invented control.'
    scope['report'].setdefault('gradient_trajectory_diagnostics',[]).append(record)
    scope['report']['quality_qualification_user_decision']=scope['plan']['quality_qualification_user_decision']


BEFORE="                reference=plan['reference_gradient_norms'][repetition]"
AFTER="                reference=plan['first_gradient_reference'] if repetition<2 else None"


def source():
    original=parent.parent.source();assert original.count(BEFORE)==1
    changed=original.replace(BEFORE,AFTER,1)
    assert changed.replace(AFTER,BEFORE,1)==original
    return changed


scope={**parent._worker.__globals__,'_resident':SimpleNamespace(binding=weights),'_record_trajectory':trajectory,'__doc__':__doc__}
exec(compile(source(),__file__+':unchanged_update_native_VJP_fresh_diagnostics','exec'),scope)
worker=scope['rank_main']
owned_rank=FunctionType(parent.rank_main.__code__,{**parent.rank_main.__globals__,'_worker':worker},'rank_main')


def rank_main(plan,output):
    with local.binding() as proof:owned_rank(plan,output)
    path=output/f"rank{int(os.environ['LOCAL_RANK'])}.result.json"
    result=base.read(path);result.update(local_range_binding=proof,selective_fast_VJP=False)
    base.write(path,result)


cleanup_ranks=FunctionType(parent.cleanup_ranks.__code__,{**parent.cleanup_ranks.__globals__,'__file__':__file__},'cleanup_ranks')
main=FunctionType(parent.main.__code__,{**parent.main.__globals__,'rank_main':rank_main,'validate_plan':validate_plan,
    'cleanup_ranks':cleanup_ranks,'__file__':__file__},'main')


if __name__=='__main__':main()
