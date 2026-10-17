import hashlib,json,pathlib,shutil,sys
sys.path.insert(0,'/home/kd/Desktop/proj/gemma_swe/benchmarks/training_perf')
from inference_adk_metrics import parse_metrics
from inference_adk_qwen_matched import metric_delta
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';job=root/'benchmarks/results/training_perf/gpu_queue/jobs/adk-qwen-32k-native-profile-screen-20261016-v1';specpath=root/'benchmarks/training_perf/research/inference_adk_qwen_native_profile_20261016_v1.json';load=lambda p:json.loads(p.read_text());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
receipt=load(job/'receipt.json');assert receipt['exit_code']==0 and not receipt['timed_out'];spec=load(specpath)
for path,digest in load(job/'job.json')['source_sha256'].items():assert sha(pathlib.Path(path))==digest
run=pathlib.Path(load(job/'worker/campaign_location.json')['directory']);summary=load(run/'summary.json');assert summary['diagnostic'] and not summary['valid_10minute_workload'] and not summary['ADK_actor_executed']
requests=[json.loads(line) for line in (run/'request_screen/requests.jsonl').read_text().splitlines()];responses=[json.loads(line) for line in (run/'request_screen/responses.jsonl').read_text().splitlines()]
assert len(requests)==3 and len(responses)==2;data=load(pathlib.Path(spec['data']))
for req in requests:
 assert req['payload']['prompt']==data['sessions'][req['session']]['turns'][req['turn']]['prompt_token_ids']
 assert req['payload']['seed']==42 and req['payload']['temperature']==0 and req['payload']['max_tokens']==req['payload']['min_tokens']==128
assert [r['session'] for r in responses]==[0,5]
for row in responses:assert len(row['reply']['choices'][0]['token_ids'])==128 and row['reply']['usage']['completion_tokens']==128
metrics={}
for name in ('before','after'):
 row=load(run/'request_screen'/(name+'.metrics.json'));assert parse_metrics(row['raw'])==row['metrics'];metrics[name]=row['metrics']
mtp=metric_delta(metrics['before'],metrics['after']);assert mtp==summary['mtp']
source=art/'preparation/qwen32k_native_decode_profile_v2.json';rows=load(source);assert len(rows)==6 and {r['rank'] for r in rows}==set(range(6))
parser=root/'benchmarks/training_perf/inference_qwen_decode_trace.py';c=load(run/'server_config.json');assert c['gpu_names']==['NVIDIA GeForce RTX 4090']*3+['NVIDIA GeForce RTX 5090']*3
for row in rows:
 assert sha(pathlib.Path(row['path']))==row['source_sha256'] and sha(parser)==row['analysis_sha256']
 assert row['decode_annotation_count']==59 and len(row['request_decode_intervals_us'])==2 and row['device']==c['gpu_names'][row['rank']]
 assert 0<row['non_NCCL_GPU_event_union_seconds']<=row['GPU_event_union_seconds']<=row['decode_seconds']
 assert abs(row['NCCL_only_active_seconds']-(row['GPU_event_union_seconds']-row['non_NCCL_GPU_event_union_seconds']))<1e-12
keys={k for row in rows for k in row['category_union_seconds']};aggregate={k:sum(r['category_union_seconds'].get(k,0) for r in rows) for k in sorted(keys)}
audit=dict(completed=True,promoted=False,full_quality_qualified=False,valid_10minute_comparison=False,queue_wall_seconds=receipt['wall_seconds'],
 profiled_original_prompt_tokens=[r['reply']['usage']['prompt_tokens'] for r in responses],fixed_generated_tokens_per_request=128,actual_MTP_metrics_including_warmup=mtp,
 all_six_native_rank_traces=True,total_decode_target_annotations_per_rank=59,aggregate_category_GPU_union_seconds_across_ranks=aggregate,
 last_stage_non_NCCL_seconds=rows[-1]['non_NCCL_GPU_event_union_seconds'],
 bottleneck='FP8 projections are the largest aggregate non-NCCL category. Output-stage dense GEMV/GEMM plus target/draft work make its local non-NCCL interval about2x earlier ranks. Long NCCL spans include remote-stage wait, not measured transport alone. Existing selected Mirage FP8 operations target the measured compute category; no new full persistent-model kernel claim.',
 limitations='Two instrumented cold real histories, not a600s actor or matched speed comparison. Intervals between first/last target generation_1(5) annotations include intervening draft/host waits, exclude prefill/export, and do not cover every provider boundary. Categories can overlap and aggregate GPU seconds are not wall time/MFU. Target/draft individual operation ownership is not separated. Initial parser classified GEMV asother; corrected v2 explicitly includes GEMV, with old analysis retained.',
 source_sha256={str(p):sha(p) for p in [job/'receipt.json',specpath,run/'summary.json',run/'server_config.json',run/'request_screen/requests.jsonl',run/'request_screen/responses.jsonl',run/'request_screen/before.metrics.json',run/'request_screen/after.metrics.json',source,parser,root/'benchmarks/training_perf/test_inference_qwen_decode_trace.py']})
for p in (art/'preparation/qwen32k_native_decode_profile_v1.json',source,pathlib.Path(__file__)):
 target=d/p.name
 if target.exists():assert sha(target)==sha(p)
 else:shutil.copyfile(p,target)
(d/'qwen_native_profile_closed_audit_v1.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps({k:v for k,v in audit.items() if k!='source_sha256'},indent=2))
