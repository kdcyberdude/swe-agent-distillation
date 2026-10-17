"""Bounded group1/heterogeneous pilot with byte-screened native fusions.

All model GEMMs and optimizer operations stay native. Fusions remove temporary
mask/probability/product buffers; paired3/5KV useful work is credited on its GPU.
Operation gates must pass before this worker is dispatched.
"""
import os
from pathlib import Path
from types import FunctionType,SimpleNamespace

try:
    from . import large_sft_heterogeneous_run as parent
    from . import large_sft_native_pack_fusion_attention as forward
    from . import large_sft_native_delta_attention as delta
    from . import large_sft_heterogeneous_accounting as accounting
except ImportError:
    import large_sft_heterogeneous_run as parent
    import large_sft_native_pack_fusion_attention as forward
    import large_sft_native_delta_attention as delta
    import large_sft_heterogeneous_accounting as accounting

base = parent.base
GRADIENTS = [2.2450740337371826,2.2450740337371826,2.2899341583251953]
STATS = []


def factory(plan):
    native_attention = parent.attention
    def packed_create(torch,*,enabled=False):
        core = native_attention.packed.create(torch,enabled=enabled)
        operation,stats,_ = delta.compute(torch,core)
        original = core.vjp
        core.vjp = FunctionType(original.__code__,{**original.__globals__,'_compute':operation},
            'vjp',original.__defaults__,original.__closure__)
        STATS.append(stats)
        return core
    native = SimpleNamespace(**{**vars(native_attention.native),'create':forward.create})
    packed = SimpleNamespace(**{**vars(native_attention.packed),'create':packed_create})
    function = FunctionType(native_attention.factory.__code__,{**vars(native_attention),
        'native':native,'packed':packed},'factory')
    return function(plan)


def configure_large(self,policy,owner,tokens,targets,original_report):
    parent.parent.configure_large(self,policy,owner,tokens,targets,original_report)
    before = self.prepared_work
    self.prepared_work = accounting.redistribute(before,self.rank,self.plan['operation']['actual_tokens'])
    base.write(self.output/f'rank{self.rank}.heterogeneous-useful-work.json',dict(
        rank=self.rank,original_group_work=before,executed_group_work=self.prepared_work,
        original_forward_flops=sum(row[0] for row in before.values()),
        executed_forward_flops=sum(row[0] for row in self.prepared_work.values()),
        original_backward_flops=sum(row[1] for row in before.values()),
        executed_backward_flops=sum(row[1] for row in self.prepared_work.values()),
        peer_document_length_used=True,global_useful_work_must_be_conserved=True))


def render_factory(source,profile=False):
    source,seams = parent.render_factory(source,profile)
    result = []
    for before,after,count in seams:
        if before == '                norm = float(norm_tensor)\n':
            after += '''                require(abs(norm-plan['reference_gradient_norms'][repetition])/plan['reference_gradient_norms'][repetition] <= .05,
                        f'Prospective native-fusion matched-gradient5percent gate: actual={norm}, expected={plan["reference_gradient_norms"][repetition]}')
'''
        result.append((before,after,count))
    return source,result


def make_run(*args):
    function = FunctionType(parent.make_run.__code__,{**vars(parent),
        'attention':SimpleNamespace(**{**vars(parent.attention),'factory':factory}),
        'render_factory':render_factory},'make_run',parent.make_run.__defaults__)
    return function(*args)


def rank_main(plan,output):
    group1 = SimpleNamespace(**{**vars(parent.parent),'configure_large':configure_large})
    function = FunctionType(parent.rank_main.__code__,{**vars(parent),'parent':group1,
        'make_run':make_run},'rank_main')
    try:return function(plan,output)
    finally:base.write(output/f'rank{os.environ["LOCAL_RANK"]}.native-fusion-delta.json',STATS)


def validate_plan(plan):
    parent.validate_plan(plan)
    assert plan['native_mask_softmax_pack_and_delta'] is True
    assert plan['capture_actual_linear_VJP'] is False and plan['updates'] == 2
    assert plan['reference_gradient_norms'] == GRADIENTS
    assert plan['prepared_only'] is False and all(plan['native_fusion_dispatch_conditions'].values())
    assert Path(plan['plan_path']).name == plan['job_label']+'.plan.json', 'Plan path must identify this job'
    assert Path(plan['queue_directory']).name == plan['job_label'], 'Queue path must identify this job'
    record = plan['native_fusion_operation_admission']
    assert base.sha(record['path']) == record['sha256']
    admission = base.read(record['path'])
    assert admission['admitted'] is True
    assert set(admission['closed_jobs']) == set(plan['native_fusion_required_closed_operation_jobs'])
    return plan


if __name__ == '__main__':
    group2 = parent.parent.group2
    main = FunctionType(group2.main.__code__,{**vars(group2),'rank_main':rank_main,
        'validate_plan':validate_plan,'__file__':__file__},'main')
    main()
