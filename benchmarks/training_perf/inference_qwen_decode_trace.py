"""Attribute native Qwen MTP4 decode traces without calling NCCL waits transport time."""
import argparse
from bisect import bisect_right
from collections import defaultdict
import gzip
import json
from pathlib import Path

from inference_adk_readout import sha
from inference_profile import intervals_summary


def clip(left,right,spans):
    return [(max(left,a),min(right,b)) for a,b in spans if max(left,a)<min(right,b)]


def analyze(path):
    with gzip.open(path,'rt') as stream:trace=json.load(stream)
    events=trace['traceEvents'];annotations=[e for e in events if e.get('cat')=='gpu_user_annotation' and e.get('ph')=='X']
    prefill=sorted(e['ts'] for e in annotations if e['name'].startswith('execute_context_1('))
    groups=defaultdict(list)
    for e in annotations:
        if e['name']=='execute_context_0(0)_generation_1(5)':
            groups[bisect_right(prefill,e['ts'])].append((e['ts'],e['ts']+e['dur']))
    spans=[(min(a for a,b in rows),max(b for a,b in rows)) for rows in groups.values()]
    if len(spans)!=2:raise ValueError('Require the two actual decode intervals separated by their prefill annotations')
    categories=defaultdict(list);names=defaultdict(list);all_gpu=[];noncomm=[]
    for e in events:
        if e.get('ph')!='X' or e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset') or e.get('dur',0)<=0:continue
        pieces=clip(e['ts'],e['ts']+e['dur'],spans)
        if not pieces:continue
        name=e['name'];lower=name.lower()
        category=('NCCL' if 'nccl' in lower else 'GDN_conv_recurrence' if any(k in lower for k in ('gdn','gated_delta','recurrent','causal_conv')) else
            'FP8_projection' if 'w8a8' in lower else 'dense_GEMM_GEMV' if ('gemm' in lower or 'gemv' in lower) else
            'attention' if any(k in lower for k in ('attention','flash_fwd','flash_attn')) else 'other')
        categories[category]+=pieces;names[name]+=[b-a for a,b in pieces];all_gpu+=pieces
        if category!='NCCL':noncomm+=pieces
    union=lambda xs:intervals_summary(xs)['active_union_us']
    seconds=sum(b-a for a,b in spans)/1e6;active=union(all_gpu)/1e6;noncomm_time=union(noncomm)/1e6
    rank=trace['distributedInfo']['rank']
    return dict(path=str(path),rank=rank,decode_annotation_count=sum(len(rows) for rows in groups.values()),request_decode_intervals_us=spans,device=trace['deviceProperties'][rank]['name'],decode_seconds=seconds,
        GPU_event_union_seconds=active,non_NCCL_GPU_event_union_seconds=noncomm_time,
        NCCL_only_active_seconds=active-noncomm_time,
        category_union_seconds={name:union(rows)/1e6 for name,rows in categories.items()},
        top_operations=[dict(name=name,count=len(times),sum_seconds=sum(times)/1e6) for name,times in sorted(names.items(),key=lambda x:sum(x[1]),reverse=True)[:24]],
        scope='Instrumented local decode intervals between first/last execute_context generation_1(5) target annotations in each of two128-token requests. Contains intervening draft/host waits; excludes prefill/export and does not claim complete provider wall time. Target/draft operation attribution is not separated. Category unions can overlap; NCCL can wait for other pipeline stages and is not measured transport time. Non-NCCL includes copies/other kernels, not useful MFU. No whole-job causal speedup inferred.',source_sha256=sha(path),analysis_sha256=sha(Path(__file__)))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    rows=[analyze(p) for p in sorted(args.directory.glob('rank*.pt.trace.json.gz'))]
    if len(rows)!=6 or {r['rank'] for r in rows}!=set(range(6)):raise ValueError('Require all six original native ranks')
    args.output.write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps([{k:v for k,v in r.items() if k not in ('scope','source_sha256','analysis_sha256')} for r in rows]))
