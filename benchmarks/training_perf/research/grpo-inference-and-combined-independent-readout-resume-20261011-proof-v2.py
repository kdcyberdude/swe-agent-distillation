"""Focused JSON continuation after two retained reviewer assumption failures."""
import ast,hashlib,json,math,os,resource,signal,statistics,sys,time
from collections import Counter
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo-inference-and-combined-independent-readout-resume-20261011-';S='sft31-current-placement-replay-combined-resume-20261011-'
OUT=H/(P+'review-v1.json');MD=H/(P+'guide-v1.md');FAIL=H/(P+'proof-harness-failure-v2.json')
PREPARATORY_UPPER_BOUND=10860000
def same(a,b):assert math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-10),(a,b)
def main():
 began=time.monotonic();assert os.sched_getaffinity(0)=={44} and os.environ.get('CUDA_VISIBLE_DEVICES')==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(1<<30,)*2);signal.alarm(120);sys.dont_write_bytecode=True
 inputs={};cache={};logical=[0]
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','vllm','triton','numpy','safetensors','transformers')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  write=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if write:assert path in (OUT,MD,FAIL);return
  assert path.is_relative_to(ROOT) and (path.suffix=='.json' or path.parent==H and path.name.startswith(P) and path.suffix=='.py')
  assert path.stat().st_size<=2<<20
  logical[0]+=path.stat().st_size;assert logical[0]+PREPARATORY_UPPER_BOUND<=12<<20
 sys.addaudithook(audit)
 def load(path,expected=None):
  path=Path(path).resolve()
  if path not in cache:
   raw=path.read_bytes();cache[path]=json.loads(raw);inputs[str(path)]=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
  if expected:assert inputs[str(path)]['sha256']==expected['sha256'] and ('bytes' not in expected or inputs[str(path)]['bytes']==expected['bytes'])
  return cache[path]
 def ref(path):return inputs[str(Path(path).resolve())]
 grpo_path=H/'e2b-grpo-inference-root-readout-resume-20261011-v1.json';obs_path=H/(S+'closed-observation-v1.json')
 grpo=load(grpo_path,dict(bytes=17194,sha256='2c400898236364fc8a9a9fd22b189c025f387dda400377416abee032d235a57a'))
 obs=load(obs_path,dict(bytes=9311,sha256='a19c1e46f89f3088bdba2fa3bd576b95ecb9999aa2a778317177cd1c71936b99'))
 original=H/(P+'proof-v1.py');old_raw=original.read_bytes();body=next(n for n in ast.parse(old_raw).body if isinstance(n,ast.FunctionDef) and n.name=='main').body
 first=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='paired' for t in n.targets))
 last=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='evidence' for t in n.targets))
 fn=ast.FunctionDef(name='grpo_controls',args=ast.arguments(posonlyargs=[],args=[],kwonlyargs=[],kw_defaults=[],defaults=[]),body=body[first:last]+[ast.Return(ast.Call(func=ast.Name(id='locals',ctx=ast.Load()),args=[],keywords=[]))],decorator_list=[])
 tree=ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[]));scope={**globals(),'grpo':grpo,'obs':obs,'load':load,'ref':ref}
 exec(compile(tree,'<unchanged_paired_metadata_controls>','exec'),scope);earned=scope['grpo_controls']()
 evidence={Path(r['path']).name:r for r in obs['evidence']}
 source=load(H/(S+'reader-source-closure-v1.json'),evidence[S+'reader-source-closure-v1.json']);runtime=load(H/(S+'reader-runtime-closure-v1.json'),evidence[S+'reader-runtime-closure-v1.json'])
 root=load(H/(S+'reader-root-review-v1.json'),evidence[S+'reader-root-review-v1.json']);gate=load(H/(S+'reader-finite-gate-v1.json'))
 receipt=load(evidence['receipt.json']['path'],evidence['receipt.json']);label='sft31_current_placement_replay_combined_original6_resume_20261011_v1'
 assert source['job_label']==runtime['job_label']==root['job_label']==receipt['label']==label and receipt['exit_code']==0 and not receipt['timed_out']
 assert source['actual_receipt']==root['actual_C0']==evidence['receipt.json'] and root['actual_launch']==evidence['launch.json']
 assert source['AP']==runtime['GPU_AP']==root['GPU_AP'] and source['MF']==runtime['GPU_MF']==root['GPU_MF']
 assert source['MF']['sha256']=='44d758c1b7a040ef12465ebb728084c50ea4206f1eb956d124c0a93b21339760'
 assert root['source_review_passed'] and root['root_authorized_after_C0'] and root['leases_released']
 release=root['released_owner_lease_snapshot'];assert not release['running'] and not release['pending'] and not release['sensing_error'] and datetime.fromisoformat(release['utc'])>datetime.fromisoformat(receipt['finished_utc'])
 assert source['passed'] and source['current_and_archived_sources_closed'] and source['source_count']==660 and source['unique_archives']==659
 archives=[r for r in source['source_file_pins'] if r['path'].startswith(obs['arms']['candidate']['job']+'/sources/')]
 current=[r for r in source['source_file_pins'] if r not in archives]
 assert len(current)==660 and len(archives)==659 and len({r['path'] for r in current})==660
 assert source['executed_training_source_sha256']==runtime['executed_training_source_sha256'] and runtime['placement_all42_rank_rows_verified'] and runtime['packing_fusion_fill_all6_passed']
 assert all(runtime[k] for k in ('P2_runtime_order_all6_passed','runtime_metadata_closure_passed','source_runtime_counts_and_cleanup_passed','combined_source_and_runtime_closure_passed'))
 assert runtime['actual_productive_updates']==obs['original_Adam_updates']==6 and runtime['actual_original_batch_indices']==list(range(6))
 assert runtime['actual_source_archive']==ref(H/(S+'reader-source-closure-v1.json'))==runtime['postrun_source_archive_closure']==gate['actual_source_archive']
 assert gate['actual_source_runtime']==ref(H/(S+'reader-runtime-closure-v1.json'))
 assert all(gate[k] for k in ('tensor_integrity_passed','single_full_payload_pass','terminal_matches_ordered_six_local_parameter_shards','all1320_Adam_step_scalars_exactly6','all_Adam_second_moments_nonnegative'))
 assert gate['actual_productive_updates']==6 and gate['logical_payload_bytes']==obs['finite_tensor_payload_reused_bytes']==351104240
 assert len(runtime['per_rank'])==len(runtime['gate_up_cache_all6'])==6
 for rank in runtime['per_rank']:
  layer=rank['layer'];assert rank['actual_updates']==6 and (layer['raw_gathers'],layer['async_gathers'],layer['synchronous_gathers'],layer['new_device_syncs'],layer['private_VJPs'])==(827,413,414,1661,4900) and layer['slot_epochs_at_close']==[617,210]
 for rank in runtime['gate_up_cache_all6']:
  c=rank['cache'];assert c['hits']==c['misses']==1680 and c['actual_equal_checks']==3360 and c['bytes']==c['input_bytes']==c['unconsumed_retired']==0 and not c['blocked'] and not c['failures']
 assert obs['source_runtime_finite_integrity_verified'] and obs['readout_tensor_payload_bytes']==0 and all(v is False for v in obs['qualification'].values()) and all(v is False for v in runtime['qualification'].values()) and all(v is False for v in gate['qualification'].values())
 assert not any(obs[k] for k in ('fit_qualified','numerical_qualified','performance_qualified','pilot_training_quality_qualified','broader_quality_qualified','sustained_600s_qualified','throughput_comparable','hardware_limit_reached'))
 loop=runtime['measured_loop'];performance=obs['performance']['candidate'];energy=obs['productive_board_energy'];seconds=loop['seconds']
 assert energy==loop['board_energy'] and seconds==energy['seconds']==performance['seconds'] and obs['nominal_dense_BF16_peak_TFLOPs']==1124.1
 same((energy['end_monotonic_ns']-energy['start_monotonic_ns'])/1e9,seconds)
 same(loop['useful_model_training_flops_estimate_total']/seconds/(1124.1e12)*100,performance['estimated_mfu_pct_of_nominal_dense_bf16'])
 same(loop['input_tokens']/seconds,performance['input_tokens_per_second']);same(loop['target_tokens']/seconds,performance['target_tokens_per_second']);same(loop['joules'],performance['joules']);same(energy['joules']/seconds,energy['mean_gpu_board_watts'])
 assert energy['errors']==[] and len(energy['per_gpu'])==6 and set(energy['per_gpu'])=={r['UUID'] for r in runtime['per_rank']}
 same(sum(r['joules'] for r in energy['per_gpu'].values()),energy['joules'])
 for uuid,row in energy['per_gpu'].items():
  same(row['coverage_fraction'],1);same(row['covered_seconds'],seconds);same(row['covered_joules'],row['joules'])
  first,last=energy['first_last_read_brackets'][uuid];assert first[0]<=first[1]<=energy['start_monotonic_ns'] and energy['end_monotonic_ns']<=last[0]<=last[1]
 assert performance['input_tokens']==loop['input_tokens']==58910 and performance['target_tokens']==loop['target_tokens']==2365 and performance['updates']==loop['updates']==6
 same(performance['input_tokens_per_joule'],58910/energy['joules']);same(performance['mean_update_seconds'],seconds/6)
 same(obs['whole_child_wall_seconds'],runtime['whole_child_wall_seconds']);same(obs['actual_whole_queue_wall']['candidate'],receipt['wall_seconds']);assert obs['whole_child_board_energy']==runtime['whole_child_board_energy'] and seconds<obs['whole_child_wall_seconds']<receipt['wall_seconds']
 assert obs['measurement_closed_utc']==receipt['finished_utc']
 intervals=earned['intervals']+[(datetime.fromisoformat(obs['measurement_start_utc']),datetime.fromisoformat(obs['measurement_closed_utc']),'SFT')]
 for a,b in zip(sorted(intervals),sorted(intervals)[1:]):assert a[1]<=b[0]
 catalog_path=H/'grpo-inference-and-combined-dashboard-resume-20261011-catalog-preparation-v1.json';catalog=load(catalog_path,dict(bytes=1204,sha256='2f4e173983b93850053f4d48a5a99d9aaaa500cf232a386f6b037a474ebd200f'))
 assert (ROOT/catalog['path']).resolve()==obs_path and catalog['required_sha256']==ref(obs_path)['sha256'] and catalog['recipe']=='large_sft'
 assert catalog['primary_metric']=='input_tokens_per_second' and catalog['pilot_quality'] is False and catalog['throughput_comparable'] is False and catalog['board_energy_common_interval'] is True
 assert catalog['arm_labels']==dict(candidate='^'+label+'$') and 'new reduction cohort' in catalog['cohort'] and 'candidate-only' in catalog['cohort'] and 'actual job start' in catalog['note']
 semantic=[dict(recipe='large_sft',cohort=catalog['cohort'],arm='candidate',timestamp=obs['measurement_start_utc'],metric=metric,value=value,qualified=False,provisional=True,throughput_comparable=False,baseline=None) for metric,value in [('mfu_pct',performance['estimated_mfu_pct_of_nominal_dense_bf16']),('gpu_board_watts',energy['mean_gpu_board_watts'])]]
 assert all(p['provisional'] and not p['qualified'] and p['baseline'] is None for p in semantic)
 failure=dict(schema='independent_readout_harness_failure_v2',stage='Source closure metadata pin-row interpretation',cause='660 unique current paths plus659 archive rows produce1319 entries; equality of row count to unique source_count was a reviewer assumption',original_proof=dict(path=str(original),bytes=len(old_raw),sha256=hashlib.sha256(old_raw).hexdigest()),prior_hash_checks_reused='Before this assertion, the prior bounded invocation verified all expected readout/source/runtime/full-finite/AP/MF/queue JSON hashes and exact queue placeholder resolution. No payload or source archive opened.',full_finite_report_SHA_reused=evidence[S+'reader-finite-closure-v1.json'],actual_GPU_payload_bytes=0,utc=datetime.now(timezone.utc).isoformat())
 assert not FAIL.exists();failure_raw=(json.dumps(failure,indent=2)+'\n').encode();FAIL.write_bytes(failure_raw);FAIL.chmod(0o444);original.chmod(0o444)
 own=Path(__file__).read_bytes();proof=dict(path=str(Path(__file__).resolve()),bytes=len(own),sha256=hashlib.sha256(own).hexdigest())
 gates=dict(immutable_JSON_pin_and_queue_result_joins=True,balanced12_pair_medians_all12_cases_recomputed=True,graph100_pair_normalization_and_reset_scope=True,FP32_native_BF16_conditional_actor_unchanged=True,operation_reference_pass_exact_compare_diagnostic=True,inference_energy_MFU_bandwidth_fullcycle_unknown=True,SFT_exit0_absolute_template_resolution_source_AP_MF_join_reused=True,SFT660_unique_paths1319_current_archive_rows_accounted=True,SFT42_policy_cache_P2_VJP_lifecycle_closed=True,one_existing_351104240_finite_pass_Adam6_gate_reused=True,productive_useful_F1124_1_MFU_tokens_recomputed=True,six_board_same_clock_full_coverage_power_recomputed=True,productive_child_queue_scopes_separate_no_overlap=True,catalog_exactSHA_recipe_primary_and_candidate_cohort=True,two_new_provisional_points_actual_start_no_promotion=True,all_fit_quality_comparable_sustained_holds_preserved=True)
 result=dict(schema='independent_GRPO_component_and_combined_SFT_closed_readout_review_v1',passed=True,source_review_passed=True,blockers=[],gates=gates,readout_refs=[ref(grpo_path),ref(obs_path)],catalog_preparation=ref(catalog_path),selected_JSON_evidence=list(inputs.values()),paired_recomputations=earned['paired'],SFT_recomputed=dict(useful_training_flops=loop['useful_model_training_flops_estimate_total'],productive_seconds=seconds,MFU_pct=performance['estimated_mfu_pct_of_nominal_dense_bf16'],tokens_per_second=performance['input_tokens_per_second'],six_board_joules=energy['joules'],six_board_watts=energy['mean_gpu_board_watts']),semantic_catalog_outputs=semantic,proof=proof,reused_full_finite_report=evidence[S+'reader-finite-closure-v1.json'],reuse_scope='Full report SHA verified in prior bounded same-review invocations; current continuation reads tiny finite gate only. Source/archive and finite integrity were earned earlier; no additional archive hash or tensor pass.',retained_harness_failure=dict(path=str(FAIL),bytes=len(failure_raw),sha256=hashlib.sha256(failure_raw).hexdigest()),dashboard_preservation_constraint=dict(source='Root supplied; no dashboard HTTP/dataset/builder read or mutation performed',existing_points=238,qualified_series_sha256='9fb7cb951f507336b3f0fcb1cace6f581ada76fd782299ee9e11354d971b6f38',new_points=2,qualification_promotion=False),limitations=['Synthetic represented operands preserve retained shapes; actual actor inputs and fullcycle remain held','FP32 scratch matches native route; BF16 scratch is conditional and does not change the actor','Separate eager/graph/reset cohorts; no speedup compounding, actor/token/cycle inference or measured energy','SFT six-update candidate-only new reduction cohort; numerical/fit/pilot/broader quality/comparable gain/sustained600s25%/time-to-quality held'],framework_imports=0,GPU_calls=0,tensor_model_raw_trace_source_archive_bytes=0,new_finite_payload_passes=0,created_utc=datetime.now(timezone.utc).isoformat(),resources=dict(CPU=44,math_threads=1,CUDA_VISIBLE_DEVICES='',RSS_hard_bytes=1<<30,wall_hard_seconds=120,root_admitted_metadata_cap_bytes=12<<20,single_metadata_cap_bytes=2<<20,preparation_metadata_upper_bound=PREPARATORY_UPPER_BOUND,continuation_source_metadata_bytes=logical[0],task_total_metadata_upper_bound=PREPARATORY_UPPER_BOUND+logical[0],wall_seconds=time.monotonic()-began,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 text=('Independent compact readout/catalog review PASS: 16 gates, no blockers.\n\nAll12 eager/graph paired medians reproduce from pinned worker JSON. Graph timings divide one100 reset+expand batch by100 and include equal GPU reset cost. Native FP32 scratch graph speedups span1.518–3.001x; BF16 scratch results are conditional. Smaller eager cases regress or are near neutral. These synthetic primitive screens earn operation correctness only; exact equality is diagnostic. Actor, sampler, learner, energy and whole-cycle quality/performance remain held.\n\nPinned exit0/source/runtime/count/lifecycle metadata and one existing finite pass close the six-update SFT candidate. Useful work and the fixed1124.1TFLOP/s denominator reproduce20.065887981% MFU,1837.979377244 tokens/s,62602.927965J and1953.197938467W over32.051502171s with fully covered six-board timestamps. Child/queue scopes stay separate. No tensor or source-archive bytes were read; full finite SHA is reused from earlier same-review reads and tinygate flags rechecked.\n\nThe proposed exact-SHA catalog entry is approved for two separate-cohort provisional candidate MFU/power points dated at actual job start. No baseline/gain, fit, numerical/pilot/broader quality, sustained600s/25% or time-to-quality promotion. Existing238points/qualified-series SHA9fb7cb… are root-supplied publication constraints, not a fresh dashboard verification. Catalog/status/builder/template were not changed. Two reviewer assumption failures are retained separately.\n').encode()
 assert not OUT.exists() and not MD.exists();raw=(json.dumps(result,indent=2,allow_nan=False)+'\n').encode();OUT.write_bytes(raw);MD.write_bytes(text)
 for path in (OUT,MD,Path(__file__)):path.chmod(0o444)
 signal.alarm(0);print(json.dumps(dict(passed=True,gates=len(gates),pins=[dict(path=str(OUT),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()),dict(path=str(MD),bytes=len(text),sha256=hashlib.sha256(text).hexdigest()),proof],resources=result['resources'])))
if __name__=='__main__':main()
