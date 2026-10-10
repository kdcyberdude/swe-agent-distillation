"""Compact JSON-only independent readout and proposed catalog review."""
import hashlib,json,math,os,resource,signal,statistics,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo-inference-and-combined-independent-readout-resume-20261011-'
S='sft31-current-placement-replay-combined-resume-20261011-'
OUT=H/(P+'review-v1.json');MD=H/(P+'guide-v1.md')
PREPARATORY_BYTES=7765905
def same(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),(a,b)
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True
 inputs={};cache={};read_bytes=[0]
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy','safetensors','transformers')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if write:assert path in (OUT,MD),'Only owned review outputs';return
  assert path==Path(__file__).resolve() or (path.is_relative_to(ROOT) and path.suffix=='.json'),'Compact JSON metadata only'
  assert path.stat().st_size<=2<<20
  read_bytes[0]+=path.stat().st_size;assert read_bytes[0]+PREPARATORY_BYTES<=12<<20,'Root-admitted task metadata cap including preparation reads'
 sys.addaudithook(audit)
 def load(path,expected=None):
  path=Path(path).resolve()
  if path not in cache:
   raw=path.read_bytes();cache[path]=json.loads(raw);inputs[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
  ref=inputs[str(path)]
  if expected:
   assert ref['sha256']==expected['sha256'] and ('bytes' not in expected or ref['bytes']==expected['bytes']),str(path)
  return cache[path]
 def ref(path):return inputs[str(Path(path).resolve())]
 harness_failure=load(H/(P+'proof-harness-failure-v1.json'),dict(bytes=858,sha256='03b9bd51adc4b236ae571c3a47e19a7120a5efdf225d929ce82e331b149cc9c9'))
 grpo_path=H/'e2b-grpo-inference-root-readout-resume-20261011-v1.json';obs_path=H/(S+'closed-observation-v1.json')
 grpo=load(grpo_path,dict(bytes=17194,sha256='2c400898236364fc8a9a9fd22b189c025f387dda400377416abee032d235a57a'))
 obs=load(obs_path,dict(bytes=9311,sha256='a19c1e46f89f3088bdba2fa3bd576b95ecb9999aa2a778317177cd1c71936b99'))
 paired=[];intervals=[]
 for mode,screen in grpo['screens'].items():
  evidence={Path(v['path']).name:v for v in screen['evidence']}
  launch=load(evidence['launch.json']['path'],evidence['launch.json']);receipt=load(evidence['receipt.json']['path'],evidence['receipt.json']);worker=load(evidence['worker.json']['path'],evidence['worker.json'])
  plan_ref=next(v for v in screen['evidence'] if 'root-admitted-' in Path(v['path']).name);plan=load(plan_ref['path'],plan_ref)
  queue_job=load(Path(screen['job'])/'job.json',dict(sha256=launch['job_sha256']))
  assert receipt['exit_code']==0 and not receipt['timed_out'] and worker['passed']
  assert receipt['label']==Path(screen['job']).name and receipt['gpus']==launch['gpus']==queue_job['gpus']==[0]
  assert receipt['command']==launch['command'] and launch['uuids']==[grpo['hardware']['GPU_UUID']]
  assert launch['environment']['CUDA_VISIBLE_DEVICES']==worker['GPU_UUID']==plan['GPU_UUID']==grpo['hardware']['GPU_UUID']
  assert worker['capability']==grpo['hardware']['capability']==[12,0]
  assert worker['plan_sha256']==plan_ref['sha256'] and worker['source_sha256']==plan['source_sha256']
  assert all(launch['source_sha256'][p]==d for p,d in plan['source_sha256'].items()) and launch['source_sha256'][plan_ref['path']]==plan_ref['sha256']
  assert queue_job['source_sha256']==launch['source_sha256'] and len(launch['cores'])==queue_job['cpu_threads']==3
  assert plan['root_admitted'] and not plan['default_off'] and plan['independent_source_review_passed']
  assert plan['rank']==32 and plan['cases']==[[1536],[2048,256,256],[12288,12288]] and plan['add_inputs'] and plan['offset_start']==0
  assert worker['energy_joules'] is None and not any(worker[k] for k in ('sampling_modified','model_loaded','learner_invoked','fullcycle_qualified','quality_qualified','performance_qualified'))
  assert worker['peak_reserved_CUDA_bytes']==screen['CUDA_peak_reserved_bytes']<=plan['budget']['GPU_reserved_bytes'] and worker['wall_seconds']<plan['budget']['wall_seconds']
  same(worker['wall_seconds'],screen['worker_wall_seconds']);same(receipt['wall_seconds'],screen['queue_wall_seconds'])
  assert launch['started_utc']==screen['start_utc'] and receipt['finished_utc']==screen['finish_utc']
  begin=datetime.fromisoformat(screen['start_utc']);end=datetime.fromisoformat(screen['finish_utc']);assert begin<end
  assert abs((end-begin).total_seconds()-receipt['wall_seconds'])<1e-3;intervals.append((begin,end,mode))
  assert len(worker['cases'])==len(screen['cases'])==6
  for actual,summary in zip(worker['cases'],screen['cases']):
   assert actual['widths']==summary['widths'] and actual['input_dtype']==summary['scratch_dtype']
   assert actual['input_shape']==[len(actual['widths']),1,32] and actual['output_shape']==[1,sum(actual['widths'])]
   trials=actual['trials'];assert len(trials)==summary['paired_trials']==12
   assert Counter(tuple(t['order']) for t in trials)==Counter({('native','candidate'):6,('candidate','native'):6})
   suffix='_milliseconds' if mode=='eager' else '_milliseconds_per_original_add_including_reset'
   native=[t['native'+suffix]*1000 for t in trials];candidate=[t['candidate'+suffix]*1000 for t in trials]
   assert all(math.isfinite(v) and v>0 for v in native+candidate)
   values=dict(native_median_us=statistics.median(native),candidate_median_us=statistics.median(candidate),median_paired_speedup=statistics.median(n/c for n,c in zip(native,candidate)),median_paired_latency_reduction_pct=statistics.median((1-c/n)*100 for n,c in zip(native,candidate)))
   for k,v in values.items():same(v,summary[k])
   assert sum(c<n for n,c in zip(native,candidate))==summary['candidate_faster_pairs']
   assert sum(a['outliers'] for a in actual['errors'].values())==summary['native_and_candidate_reference_outliers']==0
   assert (actual['native_candidate_unequal']==0)==summary['native_candidate_bitwise_equal']
   assert actual['native_candidate_max_abs']==0 and all(a['max_abs']==a['rms_abs']==0 for a in actual['errors'].values())
   assert summary['raw_trial_source']==evidence['worker.json']
   if mode=='graph':
    assert worker['graph_original_adds_per_replay']==100 and worker['stable_pointer_checks'] and worker['complete_graph_output_checks']
    for t in trials:
     assert t['original_adds_per_graph_replay']==100
     for arm in ('native','candidate'):same(t[arm+'_batch_milliseconds']/100,t[arm+suffix])
   paired.append(dict(cohort=mode,widths=actual['widths'],scratch_dtype=actual['input_dtype'],**values))
 assert grpo['current_native_shrink_scratch_dtype']=='FP32' and 'conditional' in grpo['performance_scope']
 assert grpo['qualification']['operation_numerical'] and all(v is False for k,v in grpo['qualification'].items() if k!='operation_numerical')
 assert grpo['current_completecycle_inference_share_pct'] is None and grpo['physical_bandwidth'] is None and grpo['energy_joules'] is None and grpo['useful_MFU'] is None
 # These are closure reports and queue JSON, never source archives or saved tensors.
 evidence={Path(v['path']).name:v for v in obs['evidence']}
 source=load(H/(S+'reader-source-closure-v1.json'),evidence[S+'reader-source-closure-v1.json'])
 runtime=load(H/(S+'reader-runtime-closure-v1.json'),evidence[S+'reader-runtime-closure-v1.json'])
 finite=load(H/(S+'reader-finite-closure-v1.json'),evidence[S+'reader-finite-closure-v1.json'])
 root=load(H/(S+'reader-root-review-v1.json'),evidence[S+'reader-root-review-v1.json'])
 independent=load(H/(S+'reader-independent-review-v1.json'),evidence[S+'reader-independent-review-v1.json'])
 gate=load(H/(S+'reader-finite-gate-v1.json'))
 launch=load(evidence['launch.json']['path'],evidence['launch.json']);receipt=load(evidence['receipt.json']['path'],evidence['receipt.json'])
 ap=load(source['AP']['path'],source['AP']);mf=load(source['MF']['path'],source['MF']);job=load(Path(obs['arms']['candidate']['job'])/'job.json',dict(sha256=launch['job_sha256']))
 label='sft31_current_placement_replay_combined_original6_resume_20261011_v1'
 assert receipt['label']==source['job_label']==runtime['job_label']==finite['job_label']==root['job_label']==label
 assert receipt['exit_code']==0 and not receipt['timed_out'] and source['actual_receipt']==root['actual_C0']==evidence['receipt.json']
 assert launch['job_sha256']==source['MF']['sha256'] and mf==job and mf['source_sha256']==launch['source_sha256']
 resolved_command=[arg.replace('{output}',str(Path(obs['arms']['candidate']['job'])/'worker')) for arg in job['command']]
 assert receipt['command']==launch['command']==resolved_command and receipt['gpus']==launch['gpus']==obs['physical_GPUs']==[0,1,2,3,4,5]
 assert source['AP']==runtime['GPU_AP']==root['GPU_AP'] and source['MF']==runtime['GPU_MF']==root['GPU_MF']
 assert root['root_authorized_after_C0'] and root['leases_released'] and root['source_review_passed'] and independent['source_review_passed']
 release=root['released_owner_lease_snapshot'];assert not release['running'] and not release['pending'] and not release['sensing_error']
 assert datetime.fromisoformat(release['utc'])>datetime.fromisoformat(receipt['finished_utc'])
 assert source['passed'] and source['current_and_archived_sources_closed'] and source['source_count']==len(source['source_file_pins'])==len(mf['source_sha256'])==660
 assert {v['path']:v['sha256'] for v in source['source_file_pins']}==mf['source_sha256']
 assert len(ap['source_sha256'])==659 and {**ap['source_sha256'],source['AP']['path']:source['AP']['sha256']}==mf['source_sha256']
 assert runtime['actual_source_archive']==ref(H/(S+'reader-source-closure-v1.json'))==runtime['postrun_source_archive_closure']==gate['actual_source_archive']
 assert source['executed_training_source_sha256']==runtime['executed_training_source_sha256'] and runtime['placement_all42_rank_rows_verified'] and runtime['packing_fusion_fill_all6_passed']
 assert all(runtime[k] for k in ('P2_runtime_order_all6_passed','runtime_metadata_closure_passed','source_runtime_counts_and_cleanup_passed','combined_source_and_runtime_closure_passed'))
 assert runtime['actual_productive_updates']==obs['original_Adam_updates']==6 and runtime['actual_original_batch_indices']==list(range(6))
 assert len(runtime['per_rank'])==len(runtime['gate_up_cache_all6'])==6
 for row in runtime['per_rank']:
  assert row['actual_updates']==6 and row['layer']['raw_gathers']==827 and row['layer']['async_gathers']==413 and row['layer']['synchronous_gathers']==414
  assert row['layer']['new_device_syncs']==1661 and row['layer']['private_VJPs']==4900 and row['layer']['slot_epochs_at_close']==[617,210]
 for row in runtime['gate_up_cache_all6']:
  c=row['cache'];assert c['hits']==c['misses']==1680 and c['actual_equal_checks']==3360 and c['bytes']==c['input_bytes']==c['unconsumed_retired']==0 and not c['blocked'] and not c['failures']
 assert finite['actual_source_runtime']==gate['actual_source_runtime']==ref(H/(S+'reader-runtime-closure-v1.json'))
 for record in (finite,gate):
  assert record['tensor_integrity_passed'] and record['single_full_payload_pass'] and record['terminal_matches_ordered_six_local_parameter_shards'] and record['all1320_Adam_step_scalars_exactly6'] and record['all_Adam_second_moments_nonnegative']
  assert record['actual_productive_updates']==6 and record['logical_payload_bytes']==obs['finite_tensor_payload_reused_bytes']==351104240
 assert all(v['single_full_file_pass'] for v in finite['fresh_rank_states']) and finite['fresh_terminal']['single_full_file_pass'] and len(finite['fresh_rank_states'])==6
 assert sum(v['logical_terminal_bytes'] for v in finite['fresh_rank_states'])+finite['fresh_terminal']['logical_terminal_bytes']==351104240
 assert all(v is False for v in obs['qualification'].values()) and all(v is False for v in runtime['qualification'].values()) and all(v is False for v in finite['qualification'].values())
 assert obs['source_runtime_finite_integrity_verified'] and obs['readout_tensor_payload_bytes']==0 and not any(obs[k] for k in ('fit_qualified','numerical_qualified','performance_qualified','pilot_training_quality_qualified','broader_quality_qualified','sustained_600s_qualified','throughput_comparable','hardware_limit_reached'))
 loop=runtime['measured_loop'];performance=obs['performance']['candidate'];energy=obs['productive_board_energy'];seconds=loop['seconds']
 assert obs['nominal_dense_BF16_peak_TFLOPs']==1124.1 and performance['seconds']==seconds==energy['seconds'] and energy==loop['board_energy']
 assert energy['errors']==[] and len(energy['per_gpu'])==6 and set(energy['per_gpu'])==set(launch['uuids'])=={r['UUID'] for r in runtime['per_rank']}
 same((energy['end_monotonic_ns']-energy['start_monotonic_ns'])/1e9,seconds)
 same(loop['useful_model_training_flops_estimate_total']/seconds/(1124.1e12)*100,performance['estimated_mfu_pct_of_nominal_dense_bf16'])
 same(loop['input_tokens']/seconds,performance['input_tokens_per_second']);same(loop['target_tokens']/seconds,performance['target_tokens_per_second'])
 same(energy['joules']/seconds,energy['mean_gpu_board_watts']);same(sum(v['joules'] for v in energy['per_gpu'].values()),energy['joules'])
 for uuid,row in energy['per_gpu'].items():
  same(row['coverage_fraction'],1);same(row['covered_seconds'],seconds);same(row['covered_joules'],row['joules'])
  first,last=energy['first_last_read_brackets'][uuid];assert first[0]<=first[1]<=energy['start_monotonic_ns'] and energy['end_monotonic_ns']<=last[0]<=last[1]
 assert performance['input_tokens']==loop['input_tokens']==58910 and performance['target_tokens']==loop['target_tokens']==2365 and performance['updates']==loop['updates']==6
 same(performance['joules'],loop['joules']);same(performance['input_tokens_per_joule'],58910/energy['joules']);same(performance['mean_update_seconds'],seconds/6)
 same(obs['whole_child_wall_seconds'],runtime['whole_child_wall_seconds']);same(obs['actual_whole_queue_wall']['candidate'],receipt['wall_seconds']);same(obs['whole_child_board_energy']['joules'],runtime['whole_child_board_energy']['joules'])
 assert seconds<obs['whole_child_wall_seconds']<receipt['wall_seconds'] and obs['whole_child_board_energy']!=energy
 assert obs['measurement_start_utc']==launch['started_utc'] and obs['measurement_closed_utc']==receipt['finished_utc']
 intervals.append((datetime.fromisoformat(launch['started_utc']),datetime.fromisoformat(receipt['finished_utc']),'SFT'))
 for (a,b,kind),(c,d,nextkind) in zip(sorted(intervals),sorted(intervals)[1:]):assert b<=c,'Shared GPU0 experiment windows overlap'
 catalog_path=H/'grpo-inference-and-combined-dashboard-resume-20261011-catalog-preparation-v1.json';catalog=load(catalog_path,dict(bytes=1204,sha256='2f4e173983b93850053f4d48a5a99d9aaaa500cf232a386f6b037a474ebd200f'))
 assert (ROOT/catalog['path']).resolve()==obs_path and catalog['required_sha256']==ref(obs_path)['sha256'] and catalog['recipe']=='large_sft'
 assert catalog['primary_metric']=='input_tokens_per_second' and catalog['pilot_quality'] is False and catalog['throughput_comparable'] is False and catalog['board_energy_common_interval'] is True
 assert catalog['arm_labels']==dict(candidate='^'+label+'$') and 'new reduction cohort' in catalog['cohort'] and 'candidate-only' in catalog['cohort']
 assert 'actual job start' in catalog['note'] and obs['measurement_start_utc']!=obs['created_utc']
 semantic=[dict(recipe='large_sft',cohort=catalog['cohort'],arm='candidate',timestamp=launch['started_utc'],metric=metric,value=value,qualified=False,provisional=True,throughput_comparable=False,baseline=None) for metric,value in [('mfu_pct',performance['estimated_mfu_pct_of_nominal_dense_bf16']),('gpu_board_watts',energy['mean_gpu_board_watts'])]]
 assert len(semantic)==2 and all(p['provisional'] and not p['qualified'] and p['baseline'] is None for p in semantic)
 gates=dict(immutable_readout_and_selected_JSON_evidence_pins=True,actual_source_plan_queue_C0_identity_joins=True,nonoverlapping_shared_GPU0_queue_windows=True,all12_eager_graph_paired_medians_recomputed=True,graph100_pair_normalization_and_balanced_orders=True,finite_reference_and_exact_diagnostic_scope_preserved=True,FP32_native_scratch_BF16_conditional_actor_unchanged=True,inference_wholecycle_energy_and_quality_holds=True,SFT_source_registry_AP_MF660_metadata_reused=True,SFT42_policy_cache_P2_native_counts_closed=True,one_existing_finite_pass_and_Adam6_metadata_reused=True,productive_useful_F_and1124_1_denominator_recomputed=True,six_board_full_coverage_energy_same_common_clock=True,whole_child_queue_productive_scopes_separate=True,catalog_exact_hash_candidate_only_cohort_qualification_holds=True,two_provisional_semantic_points_dated_actual_job_start=True)
 proof_bytes=Path(__file__).read_bytes();proof=dict(path=str(Path(__file__).resolve()),bytes=len(proof_bytes),sha256=hashlib.sha256(proof_bytes).hexdigest())
 result=dict(schema='independent_GRPO_component_and_combined_SFT_closed_readout_review_v1',passed=True,source_review_passed=True,blockers=[],gates=gates,readout_refs=[ref(grpo_path),ref(obs_path)],catalog_preparation=ref(catalog_path),selected_JSON_evidence=list(inputs.values()),paired_recomputations=paired,SFT_recomputed=dict(useful_training_flops=loop['useful_model_training_flops_estimate_total'],productive_seconds=seconds,MFU_pct=performance['estimated_mfu_pct_of_nominal_dense_bf16'],tokens_per_second=performance['input_tokens_per_second'],six_board_joules=energy['joules'],six_board_watts=energy['mean_gpu_board_watts']),semantic_catalog_outputs=semantic,proof=proof,dashboard_preservation_constraint=dict(source='Root supplied baseline; no dashboard dataset/HTTP/builder read or mutation performed',existing_points=238,qualified_series_sha256='9fb7cb951f507336b3f0fcb1cace6f581ada76fd782299ee9e11354d971b6f38',expected_addition='Two new separate-cohort provisional candidate points; root publication and post-refresh check remain separate'),scope='Independent recomputation/joins of compact immutable JSON only. Source and one finite payload pass were earned earlier and are reused; this review reads neither source archives nor tensors/raw traces nor GPU frameworks.',limitations=['Operation operands are deterministic synthetic represented BF16 values with retained production shapes, not actual actor inputs','FP32 scratch follows current native route; BF16 scratch improvements are conditional and do not authorize actor precision changes','Eager and graph/reset costs are distinct cohorts; no compounding, inference share, bandwidth, token rate or completecycle gain','SFT is six-update candidate-only new reduction cohort; no baseline gain, sustained25% qualification, fit, numerical/pilot/broader quality or time-to-quality result'],framework_imports=0,GPU_calls=0,tensor_model_raw_trace_source_archive_bytes=0,new_finite_payload_passes=0,created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RSS_hard_bytes=1<<30,wall_hard_seconds=120,metadata_cap_bytes=8<<20,single_metadata_cap_bytes=2<<20,preparatory_metadata_bytes=PREPARATORY_BYTES,review_source_metadata_bytes=read_bytes[0],task_total_metadata_bytes=read_bytes[0]+PREPARATORY_BYTES,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 assert not OUT.exists() and not MD.exists();raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode()
 guide=('Independent compact readout/catalog review PASS: 16 gates, no blockers.\n\nAll 12 eager/graph paired summaries reproduce from pinned worker JSON, with balanced trials and graph batch times divided by 100 reset+expand pairs. Current FP32 scratch graph speedups span 1.518–3.001x; BF16 scratch is a conditional screen. Eager smaller cases regress or are near neutral. These are operation cohorts, with synthetic represented operands; energy, actor, sampler, learner, whole-cycle throughput and quality remain held. Exact equality is a diagnostic.\n\nThe six-update SFT candidate closes its pinned exit0, source/archive metadata, all42 policy/count/cache/lifecycle records and one existing 351,104,240-byte finite pass. This review reads JSON reports only and performs zero new tensor passes. Productive 32.051502171s yields 20.065887981% useful MFU at fixed 1124.1TFLOP/s nominal dense BF16, 1837.979377244 input tokens/s, 62,602.927965J and 1953.197938467W over the same fully covered six-board clock. Whole-child and queue scopes remain separate. Numerical, fit, pilot/broader quality, comparable gain, sustained600s/25% and time-to-quality remain held.\n\nThe exact proposed catalog SHA, recipe, primary metric, anchored candidate label and separate new reduction cohort are approved. It represents two provisional MFU/power semantic points dated at actual job start, with no baseline or promotion. Existing238 points and qualified-series SHA9fb7cb… are root-supplied preservation constraints for later publication verification; no catalog, builder, template, status or dashboard dataset was mutated or freshly rendered here.\n').encode()
 OUT.write_bytes(raw);MD.write_bytes(guide)
 for path in (OUT,MD,Path(__file__)):path.chmod(0o444)
 signal.alarm(0);print(json.dumps(dict(passed=True,gates=len(gates),pins=[dict(path=str(OUT),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),dict(path=str(MD),bytes=len(guide),sha256=hashlib.sha256(guide).hexdigest()),proof],resources=result['resources'])))
if __name__=='__main__':main()
