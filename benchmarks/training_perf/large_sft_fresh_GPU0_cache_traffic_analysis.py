"""Attribute retained GPU0 sampled host reads through real CUDA copy correlations."""
import argparse,json,re,resource,signal,time
from bisect import bisect_left,bisect_right
from collections import defaultdict
from pathlib import Path
try:
    from .large_sft_fresh_GPU0_packet_trace_analysis import PACKET,bounds,sha
except ImportError:
    from large_sft_fresh_GPU0_packet_trace_analysis import PACKET,bounds,sha
OWNER=re.compile(r'SFT_read_(host|encoded)\[L=(\d+),start=(\d+),fields=([^\]]+)\]')


def analyze(trace):
    events=[row for row in trace['traceEvents'] if row.get('ph')=='X' and row.get('dur',0)>0]
    packets=[row for row in events if row.get('cat')=='user_annotation' and PACKET.fullmatch(row['name'])]
    assert len(packets)==16 and {(PACKET.fullmatch(row['name']).group(1),int(PACKET.fullmatch(row['name']).group(2))) for row in packets}=={(phase,start) for phase in ('forward','backward') for start in range(24576,32768,1024)}
    assert len({row['pid'] for row in packets})==1;pid=packets[0]['pid']
    copies=[row for row in events if row.get('cat')=='gpu_memcpy']
    assert copies and all(row['args']['device']==0 for row in copies),'Missing copies or foreign GPU'
    runtime=defaultdict(list);by_correlation=defaultdict(set)
    for index,row in enumerate(copies):by_correlation[row['args']['correlation']].add(index)
    for row in events:
        if row.get('cat') in ('cuda_runtime','cuda_driver') and row['pid']==pid:runtime[row['tid']].append(row)
    for rows in runtime.values():rows.sort(key=lambda row:row['ts'])
    starts={tid:[row['ts'] for row in rows] for tid,rows in runtime.items()}
    def submitted(window,thread=None):
        first,last=bounds(window);indices=set()
        for tid,rows in runtime.items():
            if thread is not None and tid!=thread:continue
            for row in rows[bisect_left(starts[tid],first):bisect_right(starts[tid],last)]:
                if bounds(row)[1]<=last+1e-6:indices.update(by_correlation.get(row.get('args',{}).get('correlation'),()))
        return indices
    def summary(indices):
        groups=defaultdict(list)
        for index in indices:groups[copies[index]['name']].append(copies[index])
        return [dict(name=name,calls=len(rows),bytes=sum(row['args']['bytes'] for row in rows),summed_seconds=sum(row['dur'] for row in rows)/1e6)
            for name,rows in sorted(groups.items())]
    packet_rows=[];all_indices=set()
    for row in sorted(packets,key=lambda value:value['ts']):
        indices=submitted(row);all_indices.update(indices);match=PACKET.fullmatch(row['name'])
        packet_rows.append(dict(phase=match.group(1),start=int(match.group(2)),copies=summary(indices)))
    owners=defaultdict(lambda:dict(calls=0,CPU_us=0.,indices=set()))
    for row in events:
        if row.get('cat')!='user_annotation' or row['pid']!=pid:continue
        match=OWNER.fullmatch(row['name'])
        if not match:continue
        operation,layer,start,fields=match.groups();key=operation,int(layer),fields
        item=owners[key];item['calls']+=1;item['CPU_us']+=row['dur'];item['indices'].update(submitted(row,thread=row['tid']))
    assert owners,'No read-host/read-encoded annotations'
    return dict(schema='large_sft_GPU0_sampled_cache_traffic_v1',packet_samples=packet_rows,all_selected_copy_records=summary(all_indices),
        read_owners=[dict(operation=key[0],layer=key[1],fields=key[2].split(','),calls=row['calls'],CPU_annotation_seconds=row['CPU_us']/1e6,
            copies=summary(row['indices'])) for key,row in sorted(owners.items())],
        all16_packet_annotations_verified=True,whole_update_activity_budget_claimed=False,causal_cache_gain_proven=False,MFU_qualified=False,
        scope='Copy submissions attributed by actual correlation ID, including execution after CPU annotation end. Packet attribution includes all same-process runtime threads; owner attribution uses its own thread. Overlapping owner sums are not additive. Prefetch copies submitted outside an owner are unassigned. No disabled-collection-gap idle inference, whole-update extrapolation, removable-copy-time or cache-speedup claim.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--trace',type=Path,required=True);parser.add_argument('--trace-sha256',required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    resource.setrlimit(resource.RLIMIT_AS,(8*2**30,8*2**30));resource.setrlimit(resource.RLIMIT_CPU,(60,65))
    signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Bounded CPU cache traffic analysis')));signal.alarm(85)
    assert 0<args.trace.stat().st_size<=512*2**20 and sha(args.trace)==args.trace_sha256
    began=time.monotonic();result=analyze(json.loads(args.trace.read_text()))
    result.update(trace=dict(path=str(args.trace),sha256=args.trace_sha256),source=dict(path=str(Path(__file__).absolute()),sha256=sha(__file__)),
        seconds=time.monotonic()-began,CPU_seconds=resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime,
        peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as file:file.write(json.dumps(result,indent=2,allow_nan=False)+'\n')
