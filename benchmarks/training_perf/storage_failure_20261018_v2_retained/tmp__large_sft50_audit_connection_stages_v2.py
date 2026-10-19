import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
os.sched_setaffinity(0,{31});root=Path('/home/kd/Desktop/proj/gemma_swe');art=root/'benchmarks/results/training_perf/large_sft_mfu40_20261015';q=root/'benchmarks/results/training_perf/gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def ref(p):return dict(path=str(p),sha256=sha(p))
labels={n:f'large-sft50-stage3-connections{n}-profile-20261018-v2' for n in (8,32)}
for label in labels.values():
 if not (q/label/'receipt.json').exists():print(json.dumps(dict(awaiting=label)));raise SystemExit(0)
control_job=q/'large-sft50-stage3-cached-encoded-memory-20261018-v6';control=read(control_job/'worker/result.json');assert read(control_job/'receipt.json')['exit_code']==0 and control['complete'] and control['passed']
records=[];totals=(32140,32101,32212,32142,32078,32157)
expected={(rep,doc,phase,start) for rep in (0,1) for doc,total in enumerate(totals) for phase in ('forward','backward') for start in range(0,total,1024)}
for connections,label in labels.items():
 job=q/label;j=read(job/'job.json');launch=read(job/'launch.json');receipt=read(job/'receipt.json');r=read(job/'worker/result.json')
 assert receipt['exit_code']==0 and not receipt['timed_out'] and j['max_ram_gib']==64 and j['gpus']==list(range(6))
 assert launch['job_sha256']==sha(job/'job.json') and launch['source_sha256']==j['source_sha256']
 for name,digest in j['source_sha256'].items():assert sha(name)==sha(job/'sources'/digest)==digest,name
 assert r['complete'] and r['passed'] and r['optimizer_updates']==0 and r['proxy_inputs'] and not r['transport_executed']
 assert r['all_external_KV_released'] and r['streams_joined'] and r['owned_methods_restored']
 assert r['peak_Torch_reserved_plus_external_bytes']<=r['allocator_cap_bytes'] and r['unique_host_pool_bytes']==control['unique_host_pool_bytes']
 assert r['encoded_allocator_memory']['all_wrappers_and_whole_worker_peak_API_restored']
 m=r['encoded_allocator_memory'];assert len(m['samples'])==6912
 assert {(x['repetition'],x['document'],x['phase'],x['start']) for x in m['samples']}==expected
 assert len({(x['repetition'],x['document'],x['layer'],x['phase'],x['start']) for x in m['samples']})==6912
 assert set(x['layer'] for x in m['samples'])==set(range(20,29)) and r['selected_layers']==control['selected_layers']
 assert len(r['attempts'])==len(control['attempts'])==2
 assert r['immutable_setup_cache']['closed'] and r['selective_VJP']['restored']
 gradients=[]
 for actual,retained in zip(r['attempts'],control['attempts']):
  assert actual['finite'] and actual['attempt']==retained['attempt']
  assert sha(actual['gradients']['path'])==actual['gradients']['sha256']==sha(retained['gradients']['path'])==retained['gradients']['sha256'],'Unchanged per-document BF16 gradients differ'
  gradients.append(actual['gradients'])
 profile=r['connection_packet_profile'];rows=profile['samples']
 assert len(rows)==768 and {(x['repetition'],x['document'],x['phase'],x['start']) for x in rows}==expected
 assert profile['methods_restored'] and profile['original_PID_preserved']==launch['pid']
 assert profile['context_workqueue_resources']==[dict(physical_gpu=3,logical_device=0,status=0,device=0,concurrency_limit=connections,sharing_scope=0)]
 assert all(v==str(connections) for v in profile['environment'].values()) and profile['connections']==connections
 assert all(x['CUDA_stream_span_seconds']>0 for x in rows)
 records.append(dict(connections=connections,job=ref(job/'job.json'),receipt=ref(job/'receipt.json'),result=ref(job/'worker/result.json'),gradients=gradients,
  passes=[dict(repetition=rep,forward_seconds=sum(x['CUDA_stream_span_seconds'] for x in rows if x['repetition']==rep and x['phase']=='forward'),backward_seconds=sum(x['CUDA_stream_span_seconds'] for x in rows if x['repetition']==rep and x['phase']=='backward')) for rep in (0,1)],
  allocator_non_record_bound=m['non_record_allocated_upper_bound_bytes']))
before=records[0]['passes'][1];after=records[1]['passes'][1];first=before['forward_seconds']+before['backward_seconds'];second=after['forward_seconds']+after['backward_seconds']
speedup=first/second;source=art/'research_sources/large_sft50_audit_connection_stages_v2.py'
if not source.exists():source.write_bytes(Path(__file__).read_bytes())
assert source.read_bytes()==Path(__file__).read_bytes()
out=art/'stage3_connections_profile_operation_readout_v2.json'
with out.open('x') as f:f.write(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),source=ref(source),records=records,all_actual_proxy_gradient_export_bytes_match_retained_control=True,
 steady_pass_total_span_speedup=speedup,minimum_shortlist_speedup=1.05,shortlisted=speedup>=1.05,
 scope='One matched pair of stage-only proxy screens with actual layer copies, noNCCL. All original allocator/finite/closed-lifetime checks retained; this audit validates sources, identity coverage, exact exported gradients and actual driver configuration. A shortlist needs repetitions and actual-model/quality/sustained/whole-job evidence. No full-model memory admission.',actual_SFT_FLOPs_credited=0,MFU_qualified=False),indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(readout=ref(out),speedup=speedup,shortlisted=speedup>=1.05)))
