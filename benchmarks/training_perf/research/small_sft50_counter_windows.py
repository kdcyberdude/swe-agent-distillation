"""Strict accepted-prefix view; all raw records remain immutable and archived.

Guard0 and a prospective fixed1000 complete trailing samples receive no time
endpoint or byte credit. Every included timestamp still must be bit exact in
both stopped-image sweeps. Full requested-window coverage is mandatory.
"""
import importlib.util,inspect,textwrap
from pathlib import Path
HERE=Path(__file__).resolve().parent
p=HERE/'small_sft20_counter_windows.py';s=importlib.util.spec_from_file_location('sft50_counter_parent',p);parent=importlib.util.module_from_spec(s);s.loader.exec_module(parent)
require=parent.require


def prefix_records(records):
    begins=[r for r in records if r['type']=='finalization_begin'];summaries=[r for r in records if r['type']=='summary']
    require(len(begins)==len(summaries)==1,'Complete raw finalization/summary required')
    begin,summary=begins[0],summaries[0];raw=begin['completed_samples'];prefix=begin['accepted_prefix_samples']
    require(type(raw) is int and prefix==raw-1000 and prefix>1 and begin['trailing_guard_samples']==1000
            and summary['raw_completed_samples']==raw and summary['accepted_prefix_samples']==prefix
            and summary['trailing_guard_samples']==1000 and not summary['trailing_guard_included_in_time_or_bytes'],
            'Predeclared full trailing guard, never inferred from a bad sample')
    require(not any(r['type'] in ('error','final_timestamp_instability') for r in records),'No included timestamp or collector failure')
    indexed=('sample_observation','final_timestamp_snapshot','final_sample_before_validation','sample')
    for kind in indexed:
        rows=[r for r in records if r['type']==kind]
        require([r['index'] for r in rows]==list(range(raw)),'All raw samples retained in every ledger')
        if kind=='sample':require(all(r['discard_tail']==(r['index']>=prefix) for r in rows),'Exact prospectively excluded tail')
    import pm_pcie_calibration_readout_v1 as five
    five.validate_raw_five(records)  # Also validate all excluded tail metric bytes, without crediting them.
    stages=[r for r in records if r['type']=='final_timestamp_stability']
    require([r['stage'] for r in stages]==['before_metrics','after_metrics'],'Both full-image timestamp sweeps')
    for row in stages:
        changes=[r for r in records if r['type']=='discarded_tail_timestamp_change' and r['stage']==row['stage']]
        require(all(prefix<=r['index']<raw for r in changes) and row['samples_requeried']==raw
                and row['accepted_prefix_samples']==prefix and row['trailing_guard_samples']==1000
                and not row['trailing_guard_included_in_time_or_bytes'] and row['all_accepted_samples_bit_exact']
                and row['accepted_samples_requeried']==prefix-1
                and row['all_prefix_bit_exact']==row['guard0_bit_exact']
                and row['all_bit_exact']==(row['guard0_bit_exact'] and not changes), 'Truthful raw/prefix stability accounting')
    # Explicit in-memory view for the unchanged strict arithmetic reader. The
    # prefix counts/flags come from named raw fields; no raw capture is rewritten.
    view=[]
    for row in records:
        kind=row['type']
        if kind in indexed and row['index']>=prefix:continue
        if kind=='discarded_tail_timestamp_change':continue
        if kind=='finalization_begin':row={**row,'completed_samples':row['accepted_prefix_samples']}
        elif kind=='final_timestamp_stability':row={**row,'samples_requeried':row['accepted_prefix_samples'], 'all_bit_exact':row['all_prefix_bit_exact']}
        view.append(row)
    return view


source=textwrap.dedent(inspect.getsource(parent.counter_windows))
before='    samples = five.validate_raw_five(records)'
after='    records = _prefix_records(records)\n'+before
assert source.count(before)==1
scope={**vars(parent),'_prefix_records':prefix_records};exec(compile(source.replace(before,after),__file__+':prefix','exec'),scope)

def counter_windows(*args,**kwargs):
    result=scope['counter_windows'](*args,**kwargs)
    result['guard_policy']=dict(initial_complete_samples=1,trailing_complete_samples=1000,period_ns=10_000_000,
        raw_records_retained=True,included_timestamps_bit_exact=True,
        scope='Only certainly contained accepted-prefix samples contribute; complete common-window coverage still required.')
    return result
