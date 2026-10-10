"""Default-off P2P profile parser; one separately admitted raw pass, no training."""
from pathlib import Path
import ast
from collections import Counter, defaultdict
import hashlib
import json
import re
import sys

TEMPLATE = Path(__file__).with_name(
    'sft31-current-attention-centered-BF16-training-resume-20261010-profile-trace-reader-v2.py')
TEMPLATE_SHA = '8beff74d81c75ded61dbed16d92baaeb92f9406e5ffd2bdd87591194b3e25599'
P2P_CALLS = {'_issue':118, '_retire_current':118, 'enter_layer':120,
             'prefetch_next':120, 'check_current_bytes':120}
P2P_INNER = {'issuing_Work_wait':59, 'producer_ready_record':118,
             'future_FSDP_comm_ready_fence':236, 'promotion_caller_ready_wait':118,
             'consumer_retirement_join':118}


def p2p_metrics(row, details, functions):
    """Same-thread runtime/source joins. GPU intervals are never clipped to CPU issue time."""
    length, overlap = (functions[k] for k in ('length', 'overlap'))
    a,b = (row['complete_update'][k] for k in ('start_trace_us','end_trace_us'))
    def clip(items):
        return [(max(a,x),min(b,y)) for x,y in items if max(a,x)<min(b,y)]
    counts=Counter();inner=Counter();parents=defaultdict(list);issues={}
    layer_pattern=re.compile(r'(?:^|[./])layers[./](\d+)(?:[./]|$)')
    for x,y,name,tid in details['annotations']:
        if name.startswith('SFT31/P2P/'):
            require(name.startswith(tuple('SFT31/P2P/'+k+'/' for k in (*P2P_CALLS,*P2P_INNER))),
                    'Known P2P passive source method')
            method=name.split('/')[2]
            require('/rank2/update1' in name,'Actual rank2/update1 P2P label')
            if method in P2P_CALLS:counts[method]+=1
            else:inner[method]+=1
            parents[tid].append((x,y,name,None))
            if method=='_issue':
                match=re.fullmatch(r'SFT31/P2P/_issue/rank2/update1/phase([^/]+)/target(\d+)/visit(\d+)/generation(\d+)/async(True|False)/ordinal(\d+)',name)
                require(match and name not in issues,'Unique phase/target/visit/generation raw issue')
                issues[name]=dict(phase=match[1],target_layer=int(match[2]),visit=int(match[3]),
                    generation=int(match[4]),asynchronous=match[5]=='True',ordinal=int(match[6]),
                    CPU_start_trace_us=x,CPU_end_trace_us=y)
        elif name.startswith('SFT31/critical/'):
            match=layer_pattern.search(name)
            if match:parents[tid].append((x,y,name,int(match[1])))
    require(dict(counts)==P2P_CALLS and dict(inner)==P2P_INNER,
            'Exact productive P2P passive outer/inner call counts')
    require(len(issues)==118 and len(counts)+len(inner)==10,'Bounded issue/source categories')
    bythread=defaultdict(list)
    for corr,value in details['runtime'].items():
        if value is not None:bythread[value[3]].append((value[0],value[1],corr))
    ancestry={}
    for tid,items in bythread.items():
        ordered=sorted(parents[tid]);cursor=0;active=[]
        for x,y,corr in sorted(items):
            while cursor<len(ordered) and ordered[cursor][0]<=x:
                active.append(ordered[cursor]);cursor+=1
            active=[v for v in active if v[1]>=x]
            candidates=[v for v in active if v[1]>=y]
            require(len(candidates)<=COST['max_enclosing_parents'],'Bounded P2P source ancestors')
            ancestry[corr]=candidates
    issue_nccl=defaultdict(list);current_candidates=defaultdict(set)
    layer_compute=defaultdict(list);unknown=Counter();unknown_spans=defaultdict(list)
    for x,y,name,kind,corr,*_ in details['gpu']:
        spans=clip([(x,y)])
        if not spans:continue
        if details['runtime'].get(corr) is None:
            if kind=='nccl':unknown['NCCL_missing_or_ambiguous_runtime_events']+=1;unknown_spans['missing_or_ambiguous_runtime'].extend(spans)
            continue
        candidates=ancestry.get(corr,())
        if kind=='compute':
            layers={v[3] for v in candidates if v[3] is not None}
            if len(layers)==1:layer_compute[next(iter(layers))].extend(spans)
            continue
        if kind!='nccl':continue
        source={v[2] for v in candidates if v[2] in issues}
        if len(source)!=1:
            key='NCCL_no_unique_P2P_issue_source';unknown[key+'_events']+=1;unknown_spans[key].extend(spans);continue
        issue=next(iter(source));issue_nccl[issue].extend(spans)
        for parent in candidates:
            if parent[2].startswith('SFT31/P2P/prefetch_next/'):
                match=re.search(r'/target(\d+)/',parent[2])
                if match:current_candidates[issue].add(int(match[1]))
    rows=[]
    for name,fields in sorted(issues.items(),key=lambda v:v[1]['ordinal']):
        spans=issue_nccl[name];current=current_candidates[name]
        current_layer=next(iter(current)) if len(current)==1 else None
        rows.append(dict(label=name,**fields,current_layer_source_join=current_layer,
            NCCL_correlated_events=len(spans),NCCL_residence_union_seconds=length(spans),
            overlap_with_any_non_NCCL_compute_seconds=overlap(spans,details['compute']),
            overlap_with_current_layer_source_compute_seconds=overlap(spans,layer_compute[current_layer]) if current_layer is not None and layer_compute[current_layer] else None,
            overlap_with_target_layer_source_compute_seconds=overlap(spans,layer_compute[fields['target_layer']]) if layer_compute[fields['target_layer']] else None,
            target_compute_source_present=bool(layer_compute[fields['target_layer']]),
            current_compute_source_present=bool(layer_compute[current_layer]) if current_layer is not None else None))
    all_issue=[v for spans in issue_nccl.values() for v in spans]
    return dict(passive_outer_calls=dict(counts),passive_inner_calls=dict(inner),issues=rows,
        raw_issue_NCCL_residence_union_seconds=length(all_issue),
        raw_issue_NCCL_overlap_with_any_compute_seconds=overlap(all_issue,details['compute']),
        unknown_events=dict(unknown),unknown_NCCL_union_seconds={k:length(v) for k,v in unknown_spans.items()},
        source_layer_compute_union_seconds={str(k):length(v) for k,v in sorted(layer_compute.items())},
        interpretation='Raw NCCL binds only through a unique runtime correlation and containing same-thread raw issue label. Current layer uses a containing prefetch_next target; next layer uses actual issue target. Layer compute uses a unique enclosing critical source layer index. Missing layer sources or issue ancestry stay unknown; false source_present is not proof of no compute. CPU fences/waits and GPU source unions overlap and cannot be added. This is rank2 update1 concurrency under profiling, not a distributed critical path, removable cost, wire bandwidth or performance gain.')


def source_proof():
    """Only new parser and P2P attribution seams; retained parser checks are reused."""
    source,seams=parser_source(old.load(old.STREAM,'P2P_source_only_retained_stream'))
    ns={'__file__':str(old.STREAM),'__name__':'P2P_source_only_parser',
        'PRIVATE':PRIVATE,'FILL_CPU_NAMES':FILL_CPU_NAMES,'COST':COST}
    exec(compile(source,str(__file__)+':proof_recover','exec'),ns)
    annotations=[];issues=[]
    for index in range(118):
        name=f'SFT31/P2P/_issue/rank2/update1/phaseforward/target1/visit1/generation1/asyncTrue/ordinal{index}'
        issues.append(name);annotations.append((0,10,name,1))
    for method,count in P2P_CALLS.items():
        if method=='_issue':continue
        for index in range(count):
            annotations.append((0,10,f'SFT31/P2P/{method}/rank2/update1/phaseforward/target0/visit1/generation1',2))
    for method,count in P2P_INNER.items():
        annotations.extend((0,10,f'SFT31/P2P/{method}/rank2/update1',2) for _ in range(count))
    # Non-overlapping issue intervals; one observed runtime launch belongs to one issue.
    annotations=[(100+i*20,110+i*20,name,tid) if name in issues else (x,y,name,tid)
                 for i,(x,y,name,tid) in enumerate(annotations)]
    annotations.extend([(100,110,'SFT31/P2P/prefetch_next/rank2/update1/phaseforward/target0/visit1/generation1',1),
      (100,110,'SFT31/critical/rank2/update1/forward/call0/text_model.layers.0/DecoderLayer',1)])
    # Move the additional prefetch parent into the same-count category rather than adding a call.
    annotations.remove(next(v for v in annotations if v[2].startswith('SFT31/P2P/prefetch_next/') and v[3]==2))
    d=dict(annotations=annotations,runtime={7:(102,103,'cudaLaunchKernel',1,None),8:(104,105,'cudaLaunchKernel',1,None)},
        gpu=[(112,115,'nccl', 'nccl',7,None,2),(113,117,'compute','compute',8,None,2)],compute=[(113,117)])
    row={'complete_update':{'start_trace_us':0,'end_trace_us':3000}}
    result=p2p_metrics(row,d,ns)
    require(abs(result['raw_issue_NCCL_residence_union_seconds']-3e-6)<1e-12,'GPU raw issue can outlive CPU issue scope')
    require(abs(result['raw_issue_NCCL_overlap_with_any_compute_seconds']-2e-6)<1e-12,'NCCL/compute interval intersection')
    first=result['issues'][0]
    require(first['current_layer_source_join']==0 and first['current_compute_source_present']
      and not first['target_compute_source_present'],'Actual current-source join; absent target source stays explicit')
    d['runtime'][7]=None;ambiguous=p2p_metrics(row,d,ns)
    require(ambiguous['raw_issue_NCCL_residence_union_seconds']==0 and ambiguous['unknown_events'],
            'Ambiguous runtime is not attributed to raw issue')
    d['annotations']=d['annotations'][1:]
    rejected=False
    try:p2p_metrics(row,d,ns)
    except ValueError:rejected=True
    require(rejected,'Wrong passive trace count fails')
    require(scope_group('SFT31/P2P/producer_ready_record/rank2/update1')=='SFT31/P2P/producer_ready_record',
            'P2P fence group remains separate')
    require(COST['CPU']==44 and COST['annotations']==1250000 and COST['trace_bytes']==2**30,
            'Explicit source-only future cost/caps')
    print(json.dumps(dict(source_only_passed=True,focused_new_checks=7,exact_template_seams=len(SOURCE_SEAMS),
        exact_retained_parser_seams=len(seams),actual_trace_bytes=0,framework_imports=0,GPU_calls=0,
        reused_arbitrary_integer_parser_checks=True)))


raw=TEMPLATE.read_bytes()
if hashlib.sha256(raw).hexdigest()!=TEMPLATE_SHA:raise ValueError('Frozen centered parser template')
original=raw.decode()
SOURCE_SEAMS=(
 ('PREFIX="sft31-current-attention-centered-BF16-training-resume-20261010-"',
  'PREFIX="sft31-current-P2P-two-buffer-prefetch-resume-20261010-"'),
 ('JOB_LABEL="sft31_current_centered_BF16_attention_original6_profile_rank2_resume_20261010_v1"',
  'JOB_LABEL="sft31_current_forward_P2P_two_buffer_prefetch_Adam1_profile_rank2_resume_20261010_v1"'),
 ('EXPECTED_BODY="6a08d29ca18a8a1791dcdc52460011a45ca0ab583e97179a8d6f6de063d736d5"',
  'EXPECTED_BODY="26702408b07b40b6484fac51b5147f0f95d759c469e9d5daf9daafb5b0b5ceca"'),
 ('COST=dict(CPU=46,','COST=dict(CPU=44,'),
 ('"SFT31/clip_norm_scalar_readback")','"SFT31/clip_norm_scalar_readback","SFT31/P2P/")'),
 ('if name.startswith("SFT31/layer_protocol/"):','if name.startswith(("SFT31/layer_protocol/","SFT31/P2P/")):'),
 ('d=row["_details"];row["fill_kernel_diagnostics"]=fill_metrics(row,d,namespace)',
  'd=row["_details"];row["fill_kernel_diagnostics"]=fill_metrics(row,d,namespace)\n    row["P2P_prefetch_diagnostics"]=p2p_metrics(row,d,namespace)'),
 ('schema="centered_original6_rank2_complete_update_trace_readout_v1"',
  'schema="P2P_Adam1_rank2_complete_update_trace_readout_v1"'),
 ('Only rank2 productive update1, within instrumented original6 learner.',
  'Only rank2 productive update1, within instrumented P2P Adam1 learner.'),
 ('os.sched_getaffinity(0)=={46}','os.sched_getaffinity(0)=={44}'),
 ('"CPU46/math1/noCUDA"','"CPU44/math1/noCUDA"'),
 ('schema="centered_original6_rank2_trace_failure_v1"','schema="P2P_Adam1_rank2_trace_failure_v1"'),
 ('dict(affinity=[46],','dict(affinity=[44],'),
 ('if __name__=="__main__":main()',
  'if __name__=="__main__":\n    if sys.argv[1:]==["--source-proof"]:source_proof()\n    else:main()'))
source=original
for before,after in SOURCE_SEAMS:
    if source.count(before)!=1:raise ValueError('Unique P2P parser successor seam: '+before)
    source=source.replace(before,after,1)
inverse=source
for before,after in reversed(SOURCE_SEAMS):inverse=inverse.replace(after,before,1)
if inverse!=original:raise ValueError('Exact centered parser whole inverse')
ast.parse(source)
exec(compile(source,str(__file__)+':exact_P2P_successor','exec'),globals())
