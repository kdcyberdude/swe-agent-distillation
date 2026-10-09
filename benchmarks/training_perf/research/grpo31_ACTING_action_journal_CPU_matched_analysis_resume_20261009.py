"""Held scalar matched-call analysis after both original strict CPU C0 gates."""
import math
from pathlib import Path
from types import FunctionType

import grpo31_SHARED_BASE_retained_CPU_readout_resume_20261008 as original
import grpo31_ACTING_observer_profile_CPU_stage_analysis_resume_20261009 as qualified

HERE,ROOT=original.HERE,original.ROOT
PREFIX='grpo31-ACTING-action-journal-CPU-matched-analysis-'
PREP=HERE/(PREFIX+'ready-preparation-v1.json')
ACTUAL=HERE/(PREFIX+'admitted-plan-v1.json')
OUTPUT=HERE/(PREFIX+'result-v1.json')
require,sha,read=original.require,original.sha,original.read


def scalar_comparison(control, journal, tokens):
    require(type(tokens) is int and tokens>0 and all(math.isfinite(value) and value>0
        for value in (control,journal)),'Exact finite actual durations/returned token count')
    return dict(control_HTTP_seconds=control,journal_HTTP_seconds=journal,returned_tokens=tokens,
        control_tokens_per_HTTP_second=tokens/control,journal_tokens_per_HTTP_second=tokens/journal,
        speedup_descriptive_only=control/journal,HTTP_seconds_saved=control-journal,
        controlled_shared_IO_or_host_performance_isolation=False,
        performance_or_wholecycle_quality_hardware_limit_qualified=False)


def assess(plan):
    control,control_plan=qualified.closed_cpu(plan['control_CPU'])
    candidate,candidate_plan=qualified.closed_cpu(plan['journal_CPU'])
    require(control['mode']=='control' and candidate['mode']=='journal'
        and control['original_file_fsync_control'] is True
        and candidate['journal']['new_complete_action_durability_qualified_for_actual_fixed_call'] is True
        and candidate['journal']['original_individual_intermediate_file_fsync_order_preserved'] is False
        and control['ACTING']['generated_token_ids']==candidate['ACTING']['generated_token_ids'],
        'Actual qualified matched fixed-call control and explicit new durability contract')
    durations={}; phases={}
    for mode,result,source in [('control',control,control_plan),('journal',candidate,candidate_plan)]:
        transport=Path(source['artifact'])/'request/transport.json'
        require(result['late_sealed_source_sha256'].get(str(transport))==sha(transport),'Same strict CPU sealed actual transport')
        durations[mode]=read(transport)['elapsed_seconds']
        binding=source['evidence']['GPU_phase']
        require(sha(binding['path'])==binding['sha256'],'Source-bound closed actual GPU phase')
        phase=read(binding['path']);require(phase['error'] is None and phase['mode']==mode,'Actual complete mode phase')
        phases[mode]=phase['elapsed_seconds']
    compared=scalar_comparison(durations['control'],durations['journal'],control['ACTING']['tokens'])
    ack=candidate['journal']['executed_completion'];timing=ack['timing_ns']
    require(set(timing)=={'materialize_ns','frame_encode_ns','journal_write_fsync_ns'}
        and all(type(value) is int and value>=0 for value in timing.values()),'Exact host journal stage counters')
    return dict(schema='ACTING_original_fixed_call_matched_durability_scalar_analysis_v1',
        status='MATCHED_FIXED_CALL_SCALARS_ANALYZED_AFTER_STRICT_CPU_C0',comparison=compared,
        actual_phase_seconds_including_setup_cleanup=phases,
        candidate_journal_host_stage_seconds={key:value/1e9 for key,value in timing.items()},
        actual_executed_fsync_ack_count=ack['successful_action_fsync_ack_count'],
        strict_CPU_sources={'control':plan['control_CPU'],'journal':plan['journal_CPU']},
        original_current_numeric_witnesses_not_recalculated=True,original_model_or_episode_not_replayed=True,
        no_energy_measurement_or_current_hardware_bandwidth_bound=True,
        useful_next_decision='If source-qualified complete-action durability remains promising on the matched call, prepare a new multi-request journal writer and strict full original episode2 audit; preserve original1800s/60steps/seed2/SUMMARY/grader.',
        GPU_HTTP_framework_service_calls=0,original_earned_epochs=[0,1],original_pending_epochs=[2,3,4,5],
        performance_qualified=False,optimizer_admission=False,K6_admission=False,
        full_policy_quality_or_hardware_limit_authority=False)


def main():
    namespace=dict(original.__dict__,__file__=str(Path(__file__).resolve()),PREP=PREP,ACTUAL=ACTUAL,assess=assess)
    for name in ('admission','main'):
        function=original.__dict__[name]
        namespace[name]=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
    namespace['main']()


if __name__=='__main__':main()
