"""Independent source-only review of represented runtime timestamp mapping."""
import ast,hashlib,json,math,os,resource,sys,time
from copy import deepcopy
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import quote
ROOT=Path('/home/kd/Desktop/proj/gemma_swe');RESEARCH=ROOT/'benchmarks/training_perf/research'
OUTPUT_ROOT=ROOT/'benchmarks/results/training_perf';QUEUE=OUTPUT_ROOT/'gpu_queue/jobs'
P='sft31-current-placement-postcheck-recovery-resume-20261011-'
BUILDER=ROOT/'benchmarks/training_perf/improvement_timeline.py'
PREP=RESEARCH/(P+'dashboard-parser-preparation-v3.json');GUIDE=PREP.with_suffix('.md')
PRIOR=RESEARCH/(P+'dashboard-parser-independent-review-v2.json');FIXTURE=PRIOR.with_suffix('.py')
OUT=RESEARCH/(P+'dashboard-parser-independent-review-v3.json');MD=OUT.with_suffix('.md')
EXPECTED_BUILDER='031cc3f0c3d983546f06120f4b1c13b124633a4d2196066e36b9cad7f566ac5f';EXPECTED_PREP='eb849a124b6e89b9a889940564b7f3ad24a73a102924d02156743621428574f5';EXPECTED_GUIDE='32ff9afa243799b4eab63107301343821730b68910f703b4ea538976cd81df07'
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
  assert path in (BUILDER,PREP,GUIDE,PRIOR,FIXTURE,Path(__file__).resolve(),OUT,MD) and path.stat().st_size<=2<<20,'No actual evidence or other source reads'
  reads[str(path)]=reads.get(str(path),0)+path.stat().st_size;assert sum(reads.values())<=8<<20
 sys.addaudithook(audit)
 builder_pin=pin(BUILDER);prep_pin=pin(PREP);guide_pin=pin(GUIDE);prior_pin=pin(PRIOR);fixture_pin=pin(FIXTURE)
 assert builder_pin['sha256']==EXPECTED_BUILDER and prep_pin['sha256']==EXPECTED_PREP and guide_pin['sha256']==EXPECTED_GUIDE
 assert prior_pin['sha256']=='79a40247c98d3fccf23ad0211ba885ab1c5e26092fd9423dda0eee3082d6a7d2' and fixture_pin['sha256']=='73c59b9be48be3796c3cb4e723e559d3b340b812c33fe6b9fc7e5ab6504c10fb'
 prior=json.loads(PRIOR.read_bytes());prep=json.loads(PREP.read_bytes());assert prior['source_review_passed'] and not prior['blockers'] and prep['source_review_passed'] and not prep['blockers']
 source=BUILDER.read_text()
 current="for k in ('updates','seconds','input_tokens','target_tokens','useful_model_training_flops_estimate_total','joules','board_energy')"
 former="for k in ('updates','seconds','input_tokens','target_tokens','useful_model_training_flops_estimate_total','start_monotonic_ns','end_monotonic_ns','joules','board_energy')"
 old_path=P+'closed-observation-v1.json';new_path=P+'closed-observation-v2.json'
 assert source.count(current)==1 and source.count(new_path)==2 and source.count(old_path)==1
 discovery="recovered=RESEARCH/'"+new_path+"'";exclusion=",RESEARCH/'"+new_path+"'"
 assert source.count(discovery)==1 and source.count(exclusion)==1
 old=source.replace(current,former,1).replace(discovery,"recovered=RESEARCH/'"+old_path+"'",1).replace(exclusion,'',1)
 assert hashlib.sha256(old.encode()).hexdigest()==prior['builder']['sha256']
 tree=ast.parse(source);names=('instant','finite','placement_observation');nodes=[next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names]
 fixture_tree=ast.parse(FIXTURE.read_text());body=next(n.body for n in fixture_tree.body if isinstance(n,ast.FunctionDef) and n.name=='main')
 first=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='scope' for t in n.targets));last=next(i for i,n in enumerate(body) if isinstance(n,ast.FunctionDef) and n.name=='invoke')
 # Reuse only the already reviewed RAM fixture construction, not its tests or writes.
 env=dict(Path=Path,ROOT=ROOT,RESEARCH=RESEARCH,OUTPUT_ROOT=OUTPUT_ROOT,QUEUE=QUEUE,P=P,math=math,os=os,quote=quote,datetime=datetime,timezone=timezone,deepcopy=deepcopy,prep=prep,tree=tree,nodes=nodes,ast=ast)
 exec(compile(ast.Module(body=body[first:last+1],type_ignores=[]),'<prior_review_RAM_fixture_only>','exec'),env)
 parser=env['parse'];Meta=env['Meta'];data=deepcopy(env['data']);records=deepcopy(env['records']);links=deepcopy(env['evidence']);jobs=deepcopy(env['jobs']);refs=env['refs']
 represented=records[refs['runtime_closure']['path']]['measured_loop']
 for k in ('start_monotonic_ns','end_monotonic_ns'):represented.pop(k)
 assert all(k not in represented for k in ('start_monotonic_ns','end_monotonic_ns'))
 loop=data['performance']['candidate'];board=represented['board_energy']
 assert loop['start_monotonic_ns']==board['start_monotonic_ns'] and loop['end_monotonic_ns']==board['end_monotonic_ns'] and loop['board_energy']==board
 def invoke(value=data,values=records,func=parser):
  meta=Meta(values,links);saved=deepcopy(jobs);result=func(deepcopy(value),meta,jobs);assert jobs==saved;return result,meta
 accepted,meta=invoke();assert accepted and accepted['CPU_recovered_postcheck'] and not meta.warnings
 old_tree=ast.parse(old);old_scope={k:env['scope'][k] for k in ('Path','ROOT','OUTPUT','QUEUE','RESEARCH','math','os','quote','datetime','timezone')}
 exec(compile(ast.Module(body=[next(n for n in old_tree.body if isinstance(n,ast.FunctionDef) and n.name==name) for name in names],type_ignores=[]),'<exact_retained_V2_parser>','exec'),old_scope)
 result,meta=invoke(func=old_scope['placement_observation']);assert result is None and any('runtime-measured interval' in w for w in meta.warnings)
 negatives=[]
 def reject(name,value=data,values=records):
  result,meta=invoke(value,values);assert result is None and meta.warnings,name;negatives.append(dict(name=name,warnings=meta.warnings))
 for k in ('start_monotonic_ns','end_monotonic_ns'):
  bad=deepcopy(data);bad['performance']['candidate'][k]+=1;reject('candidate_timestamp_shift:'+k,bad)
  bad=deepcopy(data);del bad['performance']['candidate'][k];reject('candidate_timestamp_missing:'+k,bad)
 bad=deepcopy(data)
 for k in ('start_monotonic_ns','end_monotonic_ns'):
  bad['performance']['candidate'][k]+=1;bad['performance']['candidate']['board_energy'][k]+=1
 reject('self_consistent_candidate_interval_shift_rejects_exact_runtime_board',bad)
 for k in ('updates','seconds','input_tokens','target_tokens','useful_model_training_flops_estimate_total','joules'):
  bad=deepcopy(records);bad[refs['runtime_closure']['path']]['measured_loop'][k]+=1;reject('runtime_exact_scalar:'+k,values=bad)
 bad=deepcopy(records);bad[refs['runtime_closure']['path']]['measured_loop']['board_energy']=None;reject('runtime_board_missing',values=bad)
 bad=deepcopy(data);bad['performance']['candidate']['board_energy']['end_monotonic_ns']+=1;reject('candidate_board_end_shift',bad)
 bad=deepcopy(data);bad['performance']['candidate']['nominal_dense_BF16_TFLOPs']=0;bad['nominal_dense_BF16_TFLOPs']=None;reject('nominal_1124_1_missing',bad)
 bad=deepcopy(data);bad['performance']['candidate']['board_energy']['per_gpu'][env['uuids'][0]]['coverage_fraction']=.5;reject('board_coverage_incomplete',bad)
 bad=deepcopy(data);bad['schema']='sft31_current_placement_original6_closed_observation_v1';bad['status']='ACTUAL_PLACEMENT_ORIGINAL6_CLOSED_PROVISIONAL';reject('ordinary_schema_still_rejects_failed_outer',bad)
 for k in ('qualification','placement_verification','closure_verified'):
  bad=deepcopy(data);bad[k]=None;reject('inherited_malformed:'+k,bad)
 for k,v in (('fit_qualified',True),('throughput_comparable',True),('P2P_bandwidth',1)):
  bad=deepcopy(data);bad[k]=v;reject('unearned:'+k,bad)
 collect=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='collect'))
 known=ast.get_source_segment(source,next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='known_result_paths'))
 assert new_path in known and old_path not in known and new_path in collect and old_path in collect and "performance_eligible=False,throughput_comparable=False" in collect
 gates=dict(exact_frozen_V3_and_whole_V2_inverse=True,prior_V2_10gates_80negatives_reused=True,actual_represented_runtime_without_top_timestamps_accepted=True,exact_retained_V2_rejection_reproduced=True,candidate_timestamps_still_bound_to_exact_runtime_board=True,all_other_runtime_scalar_and_board_equality_retained=True,final_common_sixboard_energy_denominator_checks_retained=True,only_new_V2_observation_discovered_and_failed_activity_preserved=True,malformed_qualification_fit_bandwidth_and_generic_C0_reject=True)
 report=dict(schema='independent_exact_CPU_recovery_dashboard_parser_source_review_v3',source_review_passed=True,passed=True,blockers=[],gates=gates,negative_controls=negatives,builder=builder_pin,preparation=prep_pin,guide=guide_pin,prior_independent_review=prior_pin,reviewed_fixture_source=fixture_pin,reviewed_source_sha256={p['path']:p['sha256'] for p in (builder_pin,prep_pin,guide_pin,prior_pin,fixture_pin)},represented_runtime_shape=dict(top_timestamp_fields_present=False,timestamps_in_exact_board_energy=True),accepted_observation_contract=dict(path=str(RESEARCH/new_path),schema=data['schema'],status=data['status'],cohort=data['cohort'],outer_C0_failed_immutable=True,original_outer_exit_code=1,child_exit_code=0,nominal_dense_BF16_TFLOPs=1124.1,candidate_timestamp_source='Exact runtime measured_loop.board_energy.start_monotonic_ns/end_monotonic_ns',resource_scope=data['resource_scope'],peak_resource_observations=None,sensor_coverage=None,fit_qualified=False,all_qualification_comparison_held=True,all_bandwidth_unknown=True,actual_admission_requirement='PREP admission ref remains synthetic fixture only; actual observation must pin root_runtime_review.GPU_source_admission and root must check equality before publication'),scope='AST-only parser and previously reviewed RAM fixture construction. No actual observation, job, runtime, archive, state or trace metadata/bytes read. Synthetic timing is not actual performance. Prior V2 broad controls reused through exact whole source inverse; only timestamp mapping and literal discovery filename changed.',source_point_eligibility_earned=True,actual_point_earned=False,actual_evidence_bytes=0,actual_measurement_files_written=0,collector_rebuild_calls=0,stage_restart_calls=0,framework_imports=0,GPU_calls=0,resources=dict(CPU=43,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_cap_bytes=512<<20,wall_cap_seconds=60,source_synthetic_cap=8<<20,source_synthetic_bytes=sum(reads.values()),wall_seconds=time.monotonic()-started,peak_RSS_KiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),utc=datetime.now(timezone.utc).isoformat())
 assert not OUT.exists() and not MD.exists();OUT.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');MD.write_text('Recovery dashboard collector V3 independent source review PASS.\n\nThe exact whole-source inverse permits only removal of the two absent top-level runtime timestamp comparisons, named observation discovery from V1 to V2, and exclusion of both immutable V1 and current V2 from generic readout. A synthetic fixture matching the reported runtime shape has timestamps only in its exact board_energy and passes; the retained V2 parser rejects it. Candidate timestamps remain required and exact-board/final interval guards reject shifts, including an internally consistent shifted candidate interval. All other runtime scalars, counts, objective, source/finite/lease, malformed object, qualification and bandwidth guards are retained.\n\nPrior V2 PASS10/80 controls are reused by exact inverse. Actual observation must use nominal1124.1 and the retained root.GPU_source_admission pin, replacing the synthetic PREP placeholder; root must check that pin equality. Source eligibility only: no actual metadata/artifacts, rebuild, restart, stage or observation write. Failed outer C0 and unknown peaks/fit remain visible; comparison and quality remain held.\n')
 for p in (Path(__file__),OUT,MD):p.chmod(0o444)
 print(json.dumps(dict(passed=True,gates=len(gates),new_negatives=len(negatives),pins=[pin(p) for p in (Path(__file__),OUT,MD)],resources=report['resources'])))
if __name__=='__main__':main()
