"""Independent synthetic review of the exact CPU-recovery dashboard branch."""
import ast,hashlib,json,math,os,resource,sys,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import quote
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');RESEARCH=ROOT/'benchmarks/training_perf/research'
OUTPUT_ROOT=ROOT/'benchmarks/results/training_perf';QUEUE=OUTPUT_ROOT/'gpu_queue/jobs'
P='sft31-current-placement-postcheck-recovery-resume-20261011-'
OUT=RESEARCH/(P+'dashboard-parser-independent-review-v2.json');MD=OUT.with_suffix('.md')
BUILDER=ROOT/'benchmarks/training_perf/improvement_timeline.py'
PREP=RESEARCH/(P+'dashboard-parser-preparation-v2.json');GUIDE=PREP.with_suffix('.md')
def pin(path):
 raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def main():
 started=time.monotonic();assert os.sched_getaffinity(0)=={43} and os.environ['CUDA_VISIBLE_DEVICES']==''
 assert all(os.environ.get(k)=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
 resource.setrlimit(resource.RLIMIT_AS,(512<<20,)*2);resource.setrlimit(resource.RLIMIT_CPU,(59,59));reads={}
 def audit(event,args):
  if event=='import':assert str(args[0]).split('.')[0] not in ('torch','triton','numpy','safetensors','transformers','pynvml')
  if event!='open' or not isinstance(args[0],(str,bytes,os.PathLike)):return
  path=Path(os.fsdecode(args[0])).resolve();mode,flags=args[1:3]
  writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND))
  if writing:assert path in (OUT,MD);return
  if not path.is_relative_to(ROOT) or not path.exists():return
  assert path in (BUILDER,PREP,GUIDE,Path(__file__).resolve(),OUT,MD) and path.stat().st_size<=2<<20,'No actual evidence or other source reads'
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=8<<20
 sys.addaudithook(audit)
 builder_pin=pin(BUILDER);prep_pin=pin(PREP);guide_pin=pin(GUIDE)
 assert builder_pin==dict(path=str(BUILDER),bytes=111332,sha256='0e8024769c1417c8785d6564d138ead3497b32bdc9e18ebadf467cb79b64d345')
 assert prep_pin['sha256']=='22a1e302cc84910b165b5b7731acc32f39ee71ae4d236f04477cef799d32d113' and guide_pin['sha256']=='793da9ec47d88eb0b313afd544f2cef093dec97b0368e47c260b7730456431d1'
 prep=json.loads(PREP.read_bytes());assert prep['passed'] and not prep['blockers']
 source=BUILDER.read_text();block="            if any(type(record) is not dict for record in (recovery,validator_review,reader_review,child,root,runtime,archive,gate,tensor,lease,policy,admission)):\n                raise ValueError('Every recovered postcheck evidence record must be an object')\n"
 assert source.count(block)==1
 old=source.replace(block,'',1);before='    except (AttributeError,KeyError,TypeError,ValueError) as error:\n        meta.warnings.append(str(error)+\': placement observation\');return None'
 after='    except (KeyError,TypeError,ValueError) as error:\n        meta.warnings.append(str(error)+\': placement observation\');return None'
 assert old.count(before)==1;old=old.replace(before,after,1)
 assert hashlib.sha256(old.encode()).hexdigest()=='e005ce8dfb1f64c41b0e356bffc4e1ecbcf08b02b906c1684133a87814cd6a46'
 tree=ast.parse(source);names=('instant','finite','placement_observation');nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names]
 scope=dict(Path=Path,ROOT=ROOT,OUTPUT=OUTPUT_ROOT,QUEUE=QUEUE,RESEARCH=RESEARCH,math=math,os=os,quote=quote,datetime=datetime,timezone=timezone)
 exec(compile(ast.Module(body=nodes,type_ignores=[]),'<independent_exact_dashboard_parser_AST>','exec'),scope);parse=scope['placement_observation']
 label='sft31_current_hardware_aware_placement_original6_resume_20261011_v1';job=QUEUE/label;cohort='large_SFT_fixed_hardware_aware_rank_placement_v1';resource_scope=prep['required_recovery_resource_scope']
 refs=deepcopy(prep['exact_evidence_refs']);reader_pin=dict(path=str(RESEARCH/(P+'reader-v1.py')),bytes=17429,sha256='fc0e8f51e152918b6bd54f9bbaeeb7b6743e1e2a937c2210b85e0807eae3a70d')
 queue_pin=dict(path=str(RESEARCH.parent/'gpu_queue.py'),bytes=25281,sha256='f5d6904ef14ab0d935f4ebe6e3674ab5caea5e24f993284a5d4eeace9e77dc06')
 AP=dict(path=str(RESEARCH/'sft31-current-hardware-aware-placement-current-resume-20261011-admitted-integration-v1.json'),bytes=341893,sha256='05a1fc61bfc2f62c6976979626a338123f710c3a75271dba27180380bf0d9c39')
 MF=dict(path=str(RESEARCH/'sft31-current-hardware-aware-placement-current-resume-20261011-queue-manifest-integration-v1.json'),bytes=133289,sha256='d1171d00c81075d1c6d09d7d9c32851957ad21962b8dbd312ec49641e40d109b')
 uuids=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4','GPU-5e863c21-e0f3-44d3-5f6e-806a9e1efb67','GPU-ef79a5da-b848-4f9d-0757-fef2c475b445','GPU-7e8e4db9-0d09-83aa-6c18-5107564e3dc7','GPU-7cd4029c-4d25-a4fb-f511-553261bcb77c','GPU-1738707b-dfa6-96df-839a-a291d4272011']
 at='2026-10-10T19:08:59.442844+00:00';qual=dict(numerical=False,pilot=False,broader=False,performance=False);seconds=40.;joules=80000.;start=100000000000;end=start+int(seconds*1e9)
 board=dict(start_monotonic_ns=start,end_monotonic_ns=end,seconds=seconds,joules=joules,mean_gpu_board_watts=joules/seconds,errors=[],per_gpu={u:dict(coverage_fraction=1,covered_seconds=seconds,covered_joules=joules/6) for u in uuids})
 loop=dict(updates=6,seconds=seconds,input_tokens=58910,target_tokens=2365,useful_model_training_flops_estimate_total=7229557560377344,start_monotonic_ns=start,end_monotonic_ns=end,joules=joules,board_energy=board,input_tokens_per_second=58910/seconds,target_tokens_per_second=2365/seconds,mean_update_seconds=seconds/6,estimated_mfu_pct_of_nominal_dense_bf16=100*7229557560377344/(seconds*1124.1e12),scope='SYNTHETIC original-six fixture; no actual measurement')
 verification=dict(numerical_cohort=cohort,genuine_updates=6,verified_rank_rows=42,all42_rank_rows_verified=True,global_batch_normalization_preserved=True,global_batch_SHA_order_preserved=True,initializer_checkpoint_Adam_preserved=True,policy_UUIDs=uuids)
 data={**refs,'schema':prep['accepted_schema'],'status':prep['accepted_status'],'cohort':cohort,'arms':{'candidate':{'job':str(job)}},'measurement_closed_utc':at,'created_utc':'2026-10-10T19:54:00+00:00','placement_verification':verification,'closure_verified':dict(source_archive=True,runtime=True,finite=True,leases_released=True,finite_payload_passes=1,finite_payload_bytes=351104240,finite_tensor_count=1320,all_Adam_steps=6),'qualification':qual,'performance':{'candidate':loop},'nominal_dense_BF16_TFLOPs':1124.1,'CPU_recovered_postcheck':True,'outer_C0_failed_immutable':True,'original_outer_exit_code':1,'child_exit_code':0,'resource_scope':resource_scope,'peak_resource_observations':None,'sensor_coverage':None,'fit_qualified':False,'recovered_timing_qualified':False}
 data.update({k:False for k in ('training_quality_qualified','performance_qualified','throughput_comparable','hardware_limit_reached','sustained_target_reached')});data.update({k:None for k in ('DRAM_bandwidth','PCIe_bandwidth','P2P_bandwidth')})
 evidence={ref['path']:{**ref,'href':'synthetic/'+Path(ref['path']).name} for ref in refs.values()}
 recovery=dict(schema='exact_placement_failed_outer_postcheck_CPU_recovery_v1',job_label=label,outer_exit_code=1,child_exit_code=0,original_failure_reproduced='Exact varying-length packing volume and every fill restoration',evidence={AP['path']:AP,MF['path']:MF,refs['placement_policy']['path']:refs['placement_policy']})
 recovery.update({k:True for k in ('passed','packing_postcheck_recovery_passed','outer_C0_failed_immutable','child_metadata_original6_counts_and_cleanup_passed','all42_selected_example_and_global_objective_witnesses_passed','whole_verifier_inverse_only_rank_length_lookup','all_other_original_verifier_predicates_retained')})
 validator=dict(source_review_passed=True,blockers=[],evidence={refs['postcheck_recovery']['path']:refs['postcheck_recovery']})
 reader_review=dict(source_review_passed=True,blockers=[],reviewed_source_sha256={reader_pin['path']:reader_pin['sha256']})
 root=dict(reader=reader_pin,job_label=label,recovery_resource_scope=resource_scope,queue_source_provider=queue_pin,postcheck_recovery=refs['postcheck_recovery'],postcheck_recovery_review=refs['postcheck_recovery_review'],independent_reader_review=refs['recovery_reader_review'],observed_peak_tree_RSS_bytes=None,observed_peak_board_increment_MiB=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False,GPU_AP=AP,GPU_MF=MF,lease_aware_snapshot=dict(paused=False,sensing_error=None,running=[],pending=[],orphaned_jobs=[],availability={str(i):['free',False] for i in range(6)}))
 root.update({k:True for k in ('source_review_passed','root_authorized_after_C0','leases_released','exact_failed_outer_postcheck_recovery_authorized','sampled_resource_recovery_authorized')})
 source_sha='76e8496828b1a8efb177abf887457e15e738f8f64f5fa0a15696d9dc3dd50c47'
 runtime=dict(executed_training_source_sha256=source_sha,numerical_cohort=cohort,actual_source_archive=refs['source_archive_closure'],exact_postcheck_recovery=refs['postcheck_recovery'],resource_scope=resource_scope,peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False,actual_original_batch_indices=list(range(6)),source_runtime_counts_and_cleanup_passed=True,measured_loop=loop,per_rank=[dict(rank=i,actual_updates=6,layer=dict(slot_epochs_at_close=[617,210],layer_entries=840,private_VJPs=4900,raw_gathers=827)) for i in range(6)])
 runtime.update({k:True for k in ('combined_source_and_runtime_closure_passed','packing_fusion_fill_all6_passed','P2_runtime_order_all6_passed','placement_all42_rank_rows_verified','original_outer_C0_failed')})
 archive=dict(schema='root_actual_training_source_archive_closure_v1',AP=AP,MF=MF,actual_receipt=refs['queue_receipt'],passed=True,current_and_archived_sources_closed=True,executed_training_source_sha256=source_sha,numerical_cohort=cohort)
 finite=dict(actual_source_runtime=refs['runtime_closure'],actual_productive_updates=6,logical_payload_bytes=351104240,single_full_payload_pass=True,all1320_Adam_step_scalars_exactly6=True,original_outer_C0_failed=True,exact_postcheck_recovery=refs['postcheck_recovery'],fit_qualified=False,qualification=qual)
 gate={**finite,'tensor_integrity_passed':True,'actual_source_archive':refs['source_archive_closure']};tensor={**finite,'source_reader':reader_pin}
 records={refs['postcheck_recovery']['path']:recovery,refs['postcheck_recovery_review']['path']:validator,refs['recovery_reader_review']['path']:reader_review,refs['child_receipt']['path']:dict(exit_code=0,timed_out=False,mode='candidate',plan_SHA256=AP['sha256']),refs['root_runtime_review']['path']:root,refs['runtime_closure']['path']:runtime,refs['source_archive_closure']['path']:archive,refs['finite_gate']['path']:gate,refs['fresh_tensor_integrity']['path']:tensor,refs['placement_policy']['path']:dict(GPUs=[dict(UUID=u) for u in uuids]),refs['root_actual_admission']['path']:dict(passed=True,AP=AP,MF=MF),str(job/'receipt.json'):dict(exit_code=1,timed_out=False,reason='completed',finished_utc=at),str(job/'launch.json'):dict(uuids=uuids)}
 jobs={label:dict(status='failed',exit_code=1,gpus=list(range(6)),finish_utc=at)}
 class Meta:
  def __init__(self,values,links):self.values=values;self.links=links;self.warnings=[];self.calls=[]
  def evidence(self,path):self.calls.append(('evidence',str(path)));return deepcopy(self.links.get(str(path)))
  def load(self,path):self.calls.append(('load',str(path)));return deepcopy(self.values.get(str(path)))
 def invoke(value=data,values=records,links=evidence,jobrows=jobs):
  meta=Meta(values,links);saved=deepcopy(jobrows);result=parse(deepcopy(value),meta,jobrows);assert saved==jobrows;return result,meta
 accepted,meta=invoke();assert accepted and accepted['CPU_recovered_postcheck'] and accepted['label']==label and not meta.warnings
 assert any(link['path']==refs['queue_receipt']['path'] for link in accepted['evidence']) and any(link['path']==queue_pin['path'] for link in accepted['evidence'])
 negatives=[]
 def reject(name,value=data,values=records,links=evidence,jobrows=jobs):
  result,m=invoke(value,values,links,jobrows);assert result is None and m.warnings,name;negatives.append(dict(name=name,warnings=m.warnings,metadata_calls=len(m.calls)))
 ordinary=deepcopy(data);ordinary.update(schema='sft31_current_placement_original6_closed_observation_v1',status='ACTUAL_PLACEMENT_ORIGINAL6_CLOSED_PROVISIONAL');reject('ordinary_schema_cannot_recover_failed_C0',ordinary)
 ordinary_records=deepcopy(records);ordinary_records[str(job/'receipt.json')]['exit_code']=0;ordinary_jobs=deepcopy(jobs);ordinary_jobs[label].update(status='completed',exit_code=0)
 result,m=invoke(ordinary,ordinary_records,evidence,ordinary_jobs);assert result and not result['CPU_recovered_postcheck']
 reject('recovery_schema_cannot_claim_exit0',data,ordinary_records,evidence,ordinary_jobs)
 for value in (None,[], 'bad',1):
  result,m=invoke(value);assert result is None and m.warnings and not m.calls;negatives.append(dict(name='malformed_top_'+type(value).__name__,metadata_calls=0))
 # All twelve pinned recovered evidence records reject nonobjects in the complete parser.
 malformed_paths=[refs[n]['path'] for n in ('postcheck_recovery','postcheck_recovery_review','recovery_reader_review','child_receipt','root_runtime_review','runtime_closure','source_archive_closure','finite_gate','fresh_tensor_integrity','placement_policy','root_actual_admission')]
 for path in malformed_paths:
  for value in (None,[], 'bad',1):
   bad=deepcopy(records);bad[path]=value;reject('malformed_record:'+Path(path).name+':'+type(value).__name__,values=bad)
 for key in ('placement_verification','closure_verified','qualification','performance'):
  bad=deepcopy(data);bad[key]=None;reject('malformed_observation_'+key,bad)
 for key,value in [('runtime_closure',None),('postcheck_recovery',[])]:
  bad=deepcopy(data);bad[key]=value;reject('malformed_reference_'+key,bad)
 for name,path,edit in [('runtime_per_rank',refs['runtime_closure']['path'],lambda r:r.update(per_rank=[None]*6)),('runtime_layer',refs['runtime_closure']['path'],lambda r:r['per_rank'][0].update(layer=None)),('lease_availability',refs['root_runtime_review']['path'],lambda r:r['lease_aware_snapshot'].update(availability=[])),('lease_snapshot',refs['root_runtime_review']['path'],lambda r:r.update(lease_aware_snapshot=None)),('review_map',refs['recovery_reader_review']['path'],lambda r:r.update(reviewed_source_sha256=None)),('policy_GPU_row',refs['placement_policy']['path'],lambda r:r.update(GPUs=[None]*6))]:
  bad=deepcopy(records);edit(bad[path]);reject('nested_'+name,values=bad)
 for key,value in [('fit_qualified',True),('performance_qualified',True),('throughput_comparable',True),('P2P_bandwidth',1),('sensor_coverage','full'),('original_outer_exit_code',0)]:
  bad=deepcopy(data);bad[key]=value;reject('unearned_'+key,bad)
 for name,path,edit in [('unknown_failure',refs['postcheck_recovery']['path'],lambda r:r.update(original_failure_reproduced='generic failure')),('source_incomplete',refs['source_archive_closure']['path'],lambda r:r.update(current_and_archived_sources_closed=False)),('rank_count',refs['runtime_closure']['path'],lambda r:r['per_rank'][0]['layer'].update(private_VJPs=0)),('finite_twice',refs['finite_gate']['path'],lambda r:r.update(single_full_payload_pass=False)),('root_not_authorized',refs['root_runtime_review']['path'],lambda r:r.update(exact_failed_outer_postcheck_recovery_authorized=False)),('lease_owned',refs['root_runtime_review']['path'],lambda r:r['lease_aware_snapshot']['availability'].update({'0':['lease_reserved',False]})),('fit_cap_substitution',refs['root_runtime_review']['path'],lambda r:r.update(observed_peak_tree_RSS_bytes=180<<30))]:
  bad=deepcopy(records);edit(bad[path]);reject(name,values=bad)
 for name in ('runtime_closure','postcheck_recovery','child_receipt'):
  bad=deepcopy(data);bad[name]['sha256']='0'*64;reject('wrong_exact_pin_'+name,bad)
 bad=deepcopy(data);bad['performance']['candidate']['estimated_mfu_pct_of_nominal_dense_bf16']+=1;reject('wrong_useful_denominator',bad)
 bad=deepcopy(data);bad['performance']['candidate']['board_energy']['end_monotonic_ns']+=1;reject('mismatched_energy_interval',bad)
 collect=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='collect'))
 assert 'performance_eligible=False,throughput_comparable=False' in collect and 'peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False' in collect
 assert "status='running' if not receipt else 'failed' if receipt.get('exit_code')" in collect
 known=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='known_result_paths'))
 assert "'sft31-current-placement-postcheck-recovery-resume-20261011-closed-observation-v1.json'" in known
 gates=dict(exact_frozen_V2_and_whole_V1_robustness_inverse=True,full_synthetic_recovery_parser_positive=True,ordinary_success_schema_still_requires_exit0=True,exact_named_failure_source_runtime_onefinite_and_lease_joins=True,all42_global_objective_and_originalsix_counts_required=True,all_qualification_comparison_and_fit_held_bandwidth_unknown=True,failed_C0_activity_and_evidence_preserved=True,complete_loaded_and_nested_malformed_records_reject=True,fixed_useful_denominator_and_common_sixboard_interval=True,declared_observation_discovery_and_no_build_stage_reads=True)
 result=dict(schema='independent_exact_CPU_recovery_dashboard_parser_source_review_v2',source_review_passed=True,passed=True,blockers=[],gates=gates,builder=builder_pin,preparation=prep_pin,guide=guide_pin,reviewed_source_sha256={str(BUILDER):builder_pin['sha256'],str(PREP):prep_pin['sha256'],str(GUIDE):guide_pin['sha256']},negative_controls=negatives,accepted_observation_contract=dict(path=prep['accepted_future_observation_path'],schema=prep['accepted_schema'],status=prep['accepted_status'],cohort=cohort,original_outer_exit_code=1,child_exit_code=0,resource_scope=resource_scope,peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,recovered_timing_qualified=False,all_quality_and_comparison_held=True,all_bandwidth_unknown=True,fixed_retained_evidence_refs={k:v for k,v in refs.items() if k!='root_actual_admission'},synthetic_admission_fixture_ref=refs['root_actual_admission'],actual_admission_creation_requirement='Replace the synthetic admission fixture ref with the exact retained root_runtime_review.GPU_source_admission pin. The parser binds the admission body to root GPU_AP/MF but does not itself enforce ref equality to GPU_source_admission; root must check that equality before publishing.'),synthetic_input_shape=dict(top_fields=sorted(data),performance_candidate_fields=sorted(loop),placement_verification_fields=sorted(verification),closure_verified_fields=sorted(data['closure_verified']),evidence_ref_fields=['path','bytes','sha256']),synthetic_return_shape=dict(fields=sorted(accepted),metric_fields=sorted(accepted['metrics']),CPU_recovered_postcheck=True,failed_activity_unchanged=True),
  scope='Extracted parser/helper AST only. Complete positive and rejection fixtures use declared metadata/SHA-map collaborators; their synthetic40s/80000J values are not actual measurements. No actual runtime, archive, state, trace, job metadata or historical evidence bytes are read; no collector rebuild, watcher restart, stage mutation or measurement file is written. Exact root observation creation and watcher refresh remain root-owned; numerical, matching gain, fit, sustained and quality remain held.',actual_runtime_archive_state_trace_bytes=0,actual_measurement_files_written=0,collector_rebuild_calls=0,stage_or_restart_calls=0,framework_imports=0,GPU_calls=0,actual_point_earned=False,source_point_eligibility_earned=True,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_synthetic_bytes=sum(reads.values()),source_synthetic_cap=8<<20,wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUT.exists() and not MD.exists();OUT.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');MD.write_text('Recovery dashboard parser V2 independent source review PASS.\n\nThe ordinary closed schema remains restricted to successful C0. The separate CPU-recovered schema accepts only the named immutable failed outer/clean child, fixed source/archive/runtime/root/independent review/one-pass finite pins, all42 original-global-objective witnesses, six-rank counts, released UUID lease snapshot and consistent useful-work/time/energy interval. Failed activity and receipt links remain unchanged. Peaks, sensor coverage and fit stay unknown; comparison, quality and sustained promotion are false, and bandwidth is unmeasured.\n\nPREP2 root_actual_admission is a synthetic fixture placeholder, not retained actual evidence. Actual observation creation must replace it with the exact retained root_runtime_review.GPU_source_admission pin and check equality before publication. The parser checks the admission body against root GPU_AP/MF but does not enforce that reference equality itself.\n\nComplete synthetic positive and malformed record/nested object checks passed. Only parser AST was executed; no actual records, payloads, rebuild, restart, stage or observation writes occurred. This earns source eligibility, not an actual dashboard point. Root must create the exact observation from permitted evidence and allow the quiet watcher to refresh.\n')
 for path in (Path(__file__),OUT,MD):path.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),negatives=len(negatives),pins=[pin(p) for p in (Path(__file__),OUT,MD)],resources=result['resources'])))
if __name__=='__main__':main()
