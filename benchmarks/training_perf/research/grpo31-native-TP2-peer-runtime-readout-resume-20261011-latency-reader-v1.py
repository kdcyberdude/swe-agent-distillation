"""Default-off actual metadata-only timing closure over frozen TP2 closure."""
import ast,hashlib,math,statistics
from pathlib import Path
_file=Path(__file__).resolve();_prior=_file.with_name('grpo31-native-TP2-peer-runtime-readout-resume-20261011-reader-v1.py')
_bytes=_prior.read_bytes()
if len(_bytes)!=11237 or hashlib.sha256(_bytes).hexdigest()!='e1b6917e66194ea13ff6abcc74898b2159f967637c3c53e14dd5fc4e93fccad6':raise ValueError('Frozen independent native closure')
_original=_bytes.decode()
_seams=[
 ("LABEL='grpo31_native_TP2_peer_probe_resume_20261011_v5'","LABEL='grpo31_native_TP2_collective_latency_resume_20261011_v1'"),
 ("row['schema']=='grpo31_native_TP2_peer_probe_result_v1'","row['schema']=='grpo31_native_TP2_peer_latency_result_v1'"),
 ("row['timing_measured'] is False","row['timing_measured'] is True")]
_source=_original
for before,after in _seams:
    if _source.count(before)!=1:raise ValueError('One declared timing closure seam')
    _source=_source.replace(before,after)
_inverse=_source
for before,after in reversed(_seams):_inverse=_inverse.replace(after,before)
if _inverse!=_original:raise ValueError('Whole original closure inverse')
_tree=ast.parse(_source);_entry=_tree.body.pop()
if not isinstance(_entry,ast.If):raise ValueError('Original physical final entry')
exec(compile(_tree,str(_file)+':unchanged_native_closure','exec'),globals())
_read=read;_raw=raw;_native_close=run;CACHE={};QUEUE_BYTES=None

def raw(path,cap=2**21):
    global QUEUE_BYTES
    b=_raw(path,cap)
    if Path(path)==R/'benchmarks/results/training_perf/gpu_queue/status.json':QUEUE_BYTES=b
    return b

def read(path):
    key=str(Path(path))
    if key not in CACHE:CACHE[key]=_read(path)
    return CACHE[key]

def timing_summary(rows):
    require(type(rows)is list and len(rows)==2,'Exactly two independently checked rank reports')
    ledgers=[v['records'] for v in rows];out=[]
    for a,b in zip(*ledgers):
        key=(a['dtype'],tuple(a['shape']),a['arm'])
        require(key==(b['dtype'],tuple(b['shape']),b['arm']) and a['eager_backends']==b['eager_backends'] and a['captured_backend']==b['captured_backend'],'Matching same geometry/backends on both ranks')
        v=dict(dtype=a['dtype'],shape=a['shape'],arm=a['arm'],eager_backend=a['eager_backends'][0],graph_backend=a['captured_backend'])
        for mode in ('eager','graph'):
            arrays=[]
            for row in (a,b):
                timing=row['latency_gpu_event_ms']
                require(set(timing)=={'eager','graph','warmup_repetitions','timed_repetitions','input_ready_before_start','numerical_check_after_end','CPU_tensor_operand_transport'} and timing['warmup_repetitions']==10 and timing['timed_repetitions']==30 and timing['input_ready_before_start'] is True and timing['numerical_check_after_end'] is True and timing['CPU_tensor_operand_transport'] is False,'Exact GPU interval scope and warmup/repetition metadata')
                values=timing[mode];require(type(values)is list and len(values)==30 and all(type(x)is float and math.isfinite(x) and x>0 for x in values),'Exactly30 finite positive event durations')
                arrays.append(values)
            maxima=[max(a,b) for a,b in zip(*arrays)]
            v[mode]=dict(rank0_gpu_event_ms=arrays[0],rank1_gpu_event_ms=arrays[1],corresponding_rank_max_ms=maxima,median_rank_max_ms=statistics.median(maxima),p95_rank_max_ms=sorted(maxima)[28],mean_rank_max_ms=statistics.mean(maxima),hypothetical_120_same_shape_row_collectives_ms=120*statistics.median(maxima))
        out.append(v)
    require(len(out)==16,'Complete16 matched primitive intervals')
    for rank in rows:
        require(rank['rank_max_latency']==out and rank['timing_scope']=='30 corresponding GPU event intervals per rank/mode; max of independent durations, no cross-device clock subtraction','Independent full rank-max/quantile reconstruction equals both producer reports')
    return out

def comparisons(summary):
    index={(x['dtype'],x['shape'][0],x['arm']):x for x in summary};out=[]
    for dtype in ('torch.bfloat16','torch.float32'):
      for n in (1,2,1024):
        native=index[dtype,n,'native'];nccl=index[dtype,n,'nccl_control']
        for mode in ('eager','graph'):
            a=native[mode];b=nccl[mode]
            row=dict(dtype=dtype,shape=[n,5376],mode=mode,native_backend=native['eager_backend' if mode=='eager' else 'graph_backend'],control_backend='PYNCCL',native_rank_max_median_ms=a['median_rank_max_ms'],PyNccl_rank_max_median_ms=b['median_rank_max_ms'],native_rank_max_p95_ms=a['p95_rank_max_ms'],PyNccl_rank_max_p95_ms=b['p95_rank_max_ms'],PyNccl_over_native_median_ratio=b['median_rank_max_ms']/a['median_rank_max_ms'],native_hypothetical_120_ms=a['hypothetical_120_same_shape_row_collectives_ms'],PyNccl_hypothetical_120_ms=b['hypothetical_120_same_shape_row_collectives_ms'])
            if n<1024:
                direct=index[dtype,n,'ipc_custom_control'][mode];row.update(direct_CUSTOM_rank_max_median_ms=direct['median_rank_max_ms'],direct_CUSTOM_rank_max_p95_ms=direct['p95_rank_max_ms'],PyNccl_over_direct_CUSTOM_median_ratio=b['median_rank_max_ms']/direct['median_rank_max_ms'])
            out.append(row)
    return out

def run():
    require(not (H/(P+'latency-result-v1.json')).exists() and not (H/(P+'latency-failure-v1.json')).exists() and not (H/(P+'latency-queue-snapshot-v1.json')).exists(),'Create-only independent readout')
    C0=read(J/'receipt.json')
    require(C0['label']==LABEL and C0['exit_code']==0 and C0['reason']=='completed' and C0['timed_out'] is False and not C0.get('resource_violation'),'C0 success BEFORE other actual metadata')
    out=_native_close();rows=[CACHE[str(J/f'worker/rank{rank}.json')] for rank in range(2)]
    summary=timing_summary(rows)
    require(QUEUE_BYTES is not None,'Actual mutable queue snapshot captured once')
    path=H/(P+'latency-queue-snapshot-v1.json')
    with path.open('xb') as f:f.write(QUEUE_BYTES)
    path.chmod(0o444);snapshot=dict(path=str(path),bytes=len(QUEUE_BYTES),sha256=hashlib.sha256(QUEUE_BYTES).hexdigest())
    require(snapshot['bytes']==out['queue_snapshot']['bytes'] and snapshot['sha256']==out['queue_snapshot']['sha256'],'Immutable queue copy exact same captured bytes')
    out.update(schema='grpo31_native_TP2_actual_matched_latency_metadata_closure_v1',timing_measured=True,timing_comparisons=comparisons(summary),rank_max_latency=summary,immutable_queue_snapshot=snapshot,read_bytes=READ,timing_qualified_scope='Matched synthetic dyadic primitive CUDA-event intervals only; per-rank local clock durations combined by max',hypothetical_120_scope='120 identical sequential same-shape row reductions; ignores other actor operators, collectives and overlap',actor_or_fullcycle_gain_qualified=False,compiled_custom_equivalence_earned=False)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--readout',action='store_true');args=p.parse_args()
    if not args.readout:print('DEFAULT_OFF_TP2_LATENCY_METADATA_NO_ACTIONS')
    else:
        try:
            out=run();path=H/(P+'latency-result-v1.json')
            with path.open('x') as f:json.dump(out,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
            path.chmod(0o444);print(json.dumps(dict(passed=True,read_bytes=READ,comparisons=out['timing_comparisons'])))
        except BaseException as error:
            path=H/(P+'latency-failure-v1.json')
            if not path.exists():
                with path.open('x') as f:json.dump(dict(passed=False,error=repr(error),read_bytes=READ,no_GPU_or_payload_actions=True),f,indent=2,allow_nan=False);f.write('\n')
                path.chmod(0o444)
            raise
