"""Small hardware view built from retained, bounded metadata only."""
import hashlib
import math
from pathlib import Path


PROGRESS='benchmarks/results/training_perf/progress.json'
COUNTERS=(
    ('small_sft','benchmarks/training_perf/research/e2b-selected-PM-readout-resume-20261008-result-v1.json'),
    ('small_sft','benchmarks/training_perf/research/e2b_sft_AV_current_bandwidth_resume_20261008-readout-result-v2.json'),
    ('large_sft','benchmarks/training_perf/research/sft31-pm-gpu2-hostcache-prefix-v5-interpretation-v1.json'),
    ('large_sft','benchmarks/training_perf/research/sft31-pm-gpu2-hostcache-pcie-dram-v3-update-v1-interpretation.json'),
)
BF16_SCOPE='Useful model FLOPs / nominal dense BF16 FLOPs; excludes recomputation and extra kernel work. This is an estimate, not instruction utilization.'
MEMORY_SCOPE='Device DRAM read + write GB/s / that GPU\'s official memory bandwidth. Contained diagnostic intervals; includes other native/graphics contexts.'
PCIE_SCOPE='Device PCIe counter GB/s / negotiated Gen4 x16 encoding reference per direction. 512-byte counter granularity; packet overhead excluded. Not wire, cable-only or root-complex cut utilization.'
POWER_SCOPE='GPU board energy / its covering measured-loop interval, including waits. Excludes CPU, RAM, PSU and cooling; the installed board limit is a limit, not an ideal target.'


def counter_sources(root):
    sources=dict((path,pid) for pid,path in COUNTERS)
    research=root/'benchmarks/training_perf/research'
    for pattern in ('e2b-selected-PM-readout-resume-*-result-v*.json','e2b_sft_AV_current_bandwidth_resume_*-readout-result-v*.json'):
        for path in sorted(research.glob(pattern))[:128]:
            if path.stat().st_size<=2*2**20:sources[str(path.relative_to(root))]='small_sft'
    return [(pid,path) for path,pid in sources.items()]


def number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value)


def make_overview(meta,root,panels,jobs,now,instant):
    progress=meta.load(root/PROGRESS) or {}
    hardware={r['gpu']:r for r in progress.get('ceilings',[]) if isinstance(r,dict) and r.get('gpu') in range(6)}
    hardware_link=meta.evidence(root/PROGRESS)
    all_six=set(hardware)==set(range(6))
    total_bf16=sum(r.get('official_bf16_tflops',0) for r in hardware.values()) if all_six else None
    total_power=sum(r.get('installed_board_limit_watts',0) for r in hardware.values()) if all_six else None
    reference_notice='100% is a nominal hardware envelope, not a proven attainable training maximum. A flat line does not prove a hardware limit. Lower redundant traffic and energy can be improvements.'
    cards={}
    for panel in panels:
        charts={}
        for key,label,scope in (('mfu','Nominal dense BF16 peak',BF16_SCOPE),('memory','Official GPU memory bandwidth',MEMORY_SCOPE),('pcie_read','PCIe encoding reference per direction',PCIE_SCOPE),('pcie_write','PCIe encoding reference per direction',PCIE_SCOPE),('power','Installed six-board power limit',POWER_SCOPE)):
            charts[key]=dict(metric=key,unit='W' if key=='power' else '%',reference_value=total_power if key=='power' else 100,
                reference_label=label,reference_scope=scope,reference_evidence=[hardware_link] if hardware_link else [],references=[dict(value=total_power if key=='power' else 100,label=label,reference_scope=scope,evidence=[hardware_link] if hardware_link else [])],points=[],best_points=[],missing_reason='No retained measurement for this scope yet.',latest_summary=None)
        grpo=panel['id'].endswith('grpo')
        cards[panel['id']]=dict(id=panel['id'],title=panel['title'],summary='no qualified complete-cycle result yet' if grpo else 'Training-loop observations; quality and whole-job evidence are separate.',
            default_cohort=panel.get('default_cohort'),current_experiment=panel['current'],next_experiment=panel['next'],blocking_dependency=panel['blocking'],
            complete_cycle_qualified=False if grpo else None,charts=charts,references=[hardware_link] if hardware_link else [],evidence=panel['evidence'])

    def add(pid,key,value,at,label,cohort,scope,evidence,qualification=None,status='observation',series=None,denominator=None,gpus=None,time_kind='Actual retained experiment timestamp',qualification_utc=None):
        at=instant(at)
        if not at or not number(value) or not evidence:return None
        q=qualification or dict(numerical=False,pilot=False,broader=False)
        p=dict(id=hashlib.sha256((pid+key+label+str(at)+str(series)).encode()).hexdigest()[:18],at_utc=at,value=value,label=label,
            status=status,qualification=q,cohort=cohort,scope=scope,series=series or cohort,evidence=[e for e in evidence if e],
            reference_denominator=denominator,reference_scope=cards[pid]['charts'][key]['reference_scope'],physical_gpus=gpus or [],time_kind=time_kind,qualification_utc=instant(qualification_utc))
        cards[pid]['charts'][key]['points'].append(p)
        return p

    # Historical six-GPU observations stay separate by retained workload cohort.
    # Older Nsight PCIe percentages have a different denominator and are omitted.
    for r in progress.get('runs',[]):
        if r.get('physical_gpus')!=list(range(6)):continue
        v=r.get('scopes',{}).get('overall',{});cohort='historical:'+str(r.get('cohort'))+':'+str(r.get('protocol'))
        args=dict(pid='small_sft',at=r.get('started_utc'),label=r.get('label',''),cohort=cohort,scope='Historical fixed-batch six-GPU '+str(r.get('protocol'))+' training diagnostic; excludes setup/export. '+BF16_SCOPE,
            evidence=[hardware_link],gpus=list(range(6)),status=str(r.get('status','provisional')).replace(' ','-'),time_kind='Retained historical experiment launch')
        p=add(key='mfu',value=v.get('official_mfu_pct'),denominator=total_bf16,**args)
        if p:p['retained_qualification_detail']=r.get('qualification',{})
        args['scope']='Historical fixed-batch six-GPU '+str(r.get('protocol'))+' board power. '+POWER_SCOPE
        p=add(key='power',value=v.get('power_watts'),denominator=total_power,**args)
        if p:p['retained_qualification_detail']=r.get('qualification',{})

    # Already-qualified point metadata is reused; no new qualification is inferred.
    for panel in panels:
        pid=panel['id']
        if pid.endswith('grpo'):continue
        for event in panel['events']:
            m=event.get('metrics',{})
            if not number(m.get('useful_mfu_pct')):continue
            labels=event.get('run_labels',[]);allocations=[jobs[x].get('gpus') for x in labels if x in jobs]
            gpus=allocations[0] if allocations and all(a==allocations[0] for a in allocations) else None
            if gpus!=list(range(6)):continue
            args=dict(pid=pid,at=event['at_utc'],label=event['label'],cohort=event.get('cohort_id'),scope=event.get('scope','')+' · six-GPU measured training loop. '+BF16_SCOPE,
                evidence=event['evidence']+[hardware_link],qualification=event['qualification'],status=event['status'],gpus=gpus,time_kind=event['time_kind'],qualification_utc=event.get('qualification_utc'))
            p=add(key='mfu',value=m['useful_mfu_pct'],denominator=total_bf16,**args)
            if p:p['performance_eligible']=event.get('performance_eligible',True);p['throughput_comparable']=event.get('throughput_comparable',True);p['note']=event.get('comparison_note',event.get('note',''))
            # These three represented fields share the original measured-loop scope.
            tokens,rate,joules=event.get('input_tokens'),m.get('input_tokens_per_second'),m.get('gpu_joules')
            if all(number(x) and x>0 for x in (tokens,rate,joules)):
                args['scope']=event.get('scope','')+' · six-board measured-loop average. '+POWER_SCOPE
                common_interval=event.get('board_energy_common_interval')
                if common_interval is False:args['scope']='Diagnostic six-board energy / maximum per-rank loop interval. Board endpoints differ; common-boundary power coverage is unknown. Excludes CPU, RAM, PSU and cooling.'
                p=add(key='power',value=joules/(tokens/rate),denominator=total_power,**args)
                if p:p.update(derivation='measured-loop GPU joules / (measured-loop input tokens / input tokens per second)',covering_seconds=None if common_interval is False else tokens/rate,normalization_seconds=tokens/rate,board_energy_common_interval=common_interval,board_joules=joules,note=event.get('comparison_note',event.get('note','')))

    def bound_counter(pid,path,data,label,rows):
        job=jobs.get(label,{})
        if job.get('status')!='completed' or not instant(job.get('finish_utc')):return
        hashes=data.get('evidence_sha256',{})
        receipt_path=root/'benchmarks/results/training_perf/gpu_queue/jobs'/label/'receipt.json'
        receipt_link=meta.evidence(receipt_path)
        expected=hashes.get(str(receipt_path)) or data.get('evidence',{}).get('queue_receipt_sha256')
        if not receipt_link or expected!=receipt_link['sha256']:
            meta.warnings.append('Simple-view counter receipt SHA binding missing: '+str(path));return
        evidence=[meta.evidence(path),receipt_link,hardware_link]
        for gpu,rates,coverage in rows:
            hw=hardware.get(gpu)
            if not hw:continue
            model=hw.get('model','GPU');series=label+':GPU'+str(gpu)
            scope='Partial device measurement · physical GPU'+str(gpu)+' '+model+'; certainly-contained update/prefix sample intervals; '+str(coverage)+'% window coverage. Per-rank endpoints differ; no all-six rate sum or full-training extrapolation.'
            base=dict(pid=pid,at=job['finish_utc'],label='GPU'+str(gpu)+' · '+label,cohort=label,scope=scope,evidence=evidence,status='profiling',series=series,gpus=[gpu],time_kind='Actual closed profiling job receipt; counter interval is contained within the job')
            for key,field,denom in (('memory','dram_read_write_GB_s','official_vram_gb_s'),('pcie_read','pcie_read_GB_s','pcie_encoding_gb_s'),('pcie_write','pcie_write_GB_s','pcie_encoding_gb_s')):
                value,reference=rates.get(field),hw.get(denom)
                if number(value) and number(reference) and reference>0:
                    p=add(key=key,value=100*value/reference,denominator=reference,**base)
                    if p:p.update(rate_GB_s=value,reference_unit='GB/s',complete_allocation=False)

    for pid,relative in counter_sources(root):
        path=root/relative;d=meta.load(path)
        if not isinstance(d,dict):continue
        rows=[];label=d.get('label') or Path(d.get('job','')).name
        if d.get('schema')=='e2b_selected_AV_all6_PM_readout_v1' and d.get('status')=='ACTUAL_CURRENT_AV_ALL6_CONTAINED_COUNTERS_ADMITTED' and d.get('simultaneous_all6_device_capture') is True:
            devices=d.get('per_device',[])
            if len(devices)!=6 or {x.get('physical_GPU') for x in devices}!=set(range(6)):continue
            rows=[(x['physical_GPU'],x['covered_update'],x['covered_update'].get('coverage_pct_of_certain_scope')) for x in devices]
        elif d.get('schema')=='e2b_selected_PM_counter_readout_v1' and d.get('status')=='SELECTED_SOURCE_AND_STRICT_CONTAINED_COUNTERS_ADMITTED':
            rows=[(d['physical_GPU'],d['covered_update'],d['covered_update'].get('coverage_pct_of_certain_scope'))]
        elif d.get('schema')=='sft31_gpu2_actual_5counter_update_interpretation_v1' and d.get('status')=='Validated actual contained update counter evidence':
            rows=[(d['GPU'],d['actual_covered_rates_GB_s'],d.get('certain_scope_coverage_pct'))]
        elif d.get('schema')=='sft31_pm_prefix_interpretation_v1' and d.get('status')=='measured GPU2prefix diagnostic only':
            label='sft31_pm_gpu2_hostcache_prefix_v5_cap600_r1'
            # Bind the compact authoritative readout, not a raw counter journal.
            source=root/'benchmarks/training_perf/research/sft31-pm-gpu2-hostcache-prefix-v5-cap600-readout-v1.json'
            link=meta.evidence(source)
            if not link or d.get('evidence_sha256',{}).get(str(source))!=link['sha256']:continue
            original=meta.load(source) or {};d=dict(d,evidence_sha256=original.get('evidence_sha256',{}),evidence=original.get('evidence',{}))
            rows=[(2,dict(dram_read_write_GB_s=d['total_GB_s']),d.get('update_coverage_pct'))]
        if rows:bound_counter(pid,path,d,label,rows)

    for card in cards.values():
        for key,chart in card['charts'].items():
            chart['points']=sorted({p['id']:p for p in chart['points']}.values(),key=lambda p:(p['at_utc'],p['id']))
            points=chart['points']
            if points:
                chart['missing_reason']=None
                latest=max(p['at_utc'] for p in points);last=[p for p in points if p['at_utc']==latest]
                values=[p['value'] for p in last]
                display=(f'{min(values):.2f}–{max(values):.2f}' if len(values)>1 and min(values)!=max(values) else f'{values[-1]:.2f}')+(' W' if key=='power' else '%')
                chart['latest_summary']=dict(display=display,label='Latest measured',at_utc=latest,scope='Per-GPU range; unmatched intervals, no aggregate' if len(last)>1 and key in ('memory','pcie_read','pcie_write') else last[-1]['scope'],complete_allocation=key in ('mfu','power'),point_ids=[p['id'] for p in last])
            if key=='mfu':
                eligible=[p for p in points if p['cohort']==card['default_cohort'] and p['qualification'].get('pilot') and p.get('qualification_utc') and p.get('performance_eligible',True) and p.get('throughput_comparable',True) and p['status']!='rejected']
                best=None
                for p in sorted(eligible,key=lambda p:(p['qualification_utc'],p['value'])):
                    if best is None or p['value']>best:
                        best=p['value'];chart['best_points'].append(dict(p,at_utc=p['qualification_utc'],time_kind='Actual pilot training-quality decision',qualification_tier='pilot training-quality'))
            if card['id'].endswith('grpo'):
                chart['missing_reason']='no qualified complete-cycle result yet; genuine learner updates and complete-cycle measurements are required.'
    return dict(schema_version=1,generated_utc=now,timezone='Asia/Kolkata',notice='Each card uses actual IST dates. Dots are measured observations; steps require the matching workload and earned pilot quality. Incompatible cohorts are not connected.',
        reference_notice=reference_notice,recipes=list(cards.values()),hardware_reference=dict(physical_gpus=list(range(6)),official_dense_bf16_TF_s=total_bf16,official_DRAM_GB_s=sum(r.get('official_vram_gb_s',0) for r in hardware.values()) if all_six else None,
            installed_board_limit_W=total_power,per_gpu=list(hardware.values()),evidence=[hardware_link] if hardware_link else [],references=progress.get('references',{}),hardware_limit_proven=False))
