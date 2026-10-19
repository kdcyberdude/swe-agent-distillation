import hashlib,json,math,resource,signal,statistics,sys
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';sys.path.insert(0,str(R))
from benchmarks.training_perf import large_sft_local_range_online_probe as worker
read=lambda p:json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as f:d=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p),sha256=d)
resource.setrlimit(resource.RLIMIT_AS,(12*2**30,12*2**30));resource.setrlimit(resource.RLIMIT_CPU,(90,90));signal.alarm(90)
source=A/'research_sources'/Path(__file__).name;assert source.read_bytes()==Path(__file__).read_bytes()
D=A.parent/'gpu_queue/jobs/large-sft50-local-range-fresh-restart-20261019-v2'
receipt=read(D/'receipt.json');assert receipt['exit_code']==0 and receipt['reason']=='completed' and not receipt['timed_out']
job=read(D/'job.json');root_plan_path=Path(job['command'][job['command'].index('--plan')+1]);root_plan=read(root_plan_path)
controller=read(D/'worker/result.json');assert controller['complete'] and controller['passed'] and controller['capture_exit_code']==controller['screen_exit_code']==0
assert controller['source_sha256']==root_plan['source_sha256']
captured=read(D/'worker/capture/result.json');assert captured['complete'] and captured['methods_restored'] and captured['source_sha256']==root_plan['source_sha256']
assert captured['checkpoint_identity']==root_plan['checkpoint_identity'] and captured['fixture_sha256']==ref(Path(root_plan['inputs']))['sha256']
assert captured['checkpoint_layer_scalars']['all_checkpoint_scalar_bytes'] and captured['checkpoint_layer_scalars']['sha256']==root_plan['expected_checkpoint_layer_scalar_sha256']
assert captured['allocator_cap_bytes']==22*2**30 and 0<captured['peak_GPU_reserved_bytes']<=22*2**30
assert captured['updates']==0 and not captured['model_exported']
for tensor in captured['tensors'].values():assert ref(Path(tensor['path']))['sha256']==tensor['sha256']
plan_path=D/'worker/fresh_screen.plan.json';plan=read(plan_path);worker.validate_plan(plan)
assert controller['fresh_screen_plan_sha256']==ref(plan_path)['sha256'] and plan['source_sha256']==root_plan['source_sha256']
assert plan['fresh_capture']==ref(D/'worker/capture/result.json')
plan['native_forward_source_sha256']=hashlib.sha256(worker.ring.forward_source().encode()).hexdigest()
assert job['gpus']==list(range(6)) and job['kind']=='performance' and job['timeout_seconds']==450
for p,sha in job['source_sha256'].items():assert ref(p)['sha256']==sha,p
r=read(D/'worker/screen/result.json');assert r['source_sha256']==plan['source_sha256'] and r['policy']==plan['policy']
assert r['peak_CPU_RSS_bytes']<=8*2**30 and all(v<=8*2**30 for v in r['peak_GPU_reserved_bytes'].values())
seen=[];cases=[];FP64=[]
for row in r['devices']:
    card=row['physical_gpu'];assert card in plan['devices'] and row['native_forward_source_sha256']==plan['native_forward_source_sha256']
    for i,entry in enumerate(row['cases']):
        total=plan['lengths'][i];seen.append((card,total))
        assert entry['total_tokens']==total and entry['packets']==32 and entry['all_centered_full_vs_range_BF16_words_exact']
        assert entry['all_ring_forward_visits_closed'] and entry['geometry_prefix_of_retained_actual_QKV']
        if total==32212:
            check=entry['FP64_all32_heads'];assert check['query_heads']==list(range(32)) and check['all_legal_keys']
            assert entry['first_query_single_valid_key_exact'] and entry['zero_V_exact_query_starts']==[0,1024,31744]
            for name,c in check['checks'].items():
                assert c['passed'] and c['original_policy_passed'] and c['finite'] and not c['significant_outlier_count'] and not c['exact_zero_row_leakage_count']
                FP64.append(dict(physical_gpu=card,provider=name,positions=check['positions'],all32_query_heads=True,
                    relative_L2=c['relative_L2'],max_representation_excess_over_RMS=c['max_representation_excess_over_RMS'],significant_outliers=0,passed=True))
        assert entry['compiled_loaded_variants_before']==entry['compiled_loaded_variants_after']
        assert entry['compiled_loaded_variants_before'][0]==entry['compiled_loaded_variants_before'][1]>0
        times=entry['timings'];assert len(times)==14
        for j,t in enumerate(times):
            rotation=j//2;assert t['rotation']==rotation
            assert t['provider']==(('native','candidate') if rotation%2==0 else ('candidate','native'))[j%2]
            assert len(t['packet_seconds'])==32 and all(math.isfinite(v) and v>0 for v in t['packet_seconds'])
            assert t['wall_seconds']>0 and t['CUDA_seconds']>0 and abs(sum(t['packet_seconds'])-t['CUDA_seconds'])<1e-5
        expected={field:{name:statistics.median(t[field] for t in times if t['provider']==name) for name in ('native','candidate')} for field in ('wall_seconds','CUDA_seconds')}
        assert entry['median_seconds']==expected
        packets={name:[statistics.median(t['packet_seconds'][k] for t in times if t['provider']==name) for k in range(32)] for name in ('native','candidate')}
        assert entry['median_packet_seconds']==packets
        cases.append(dict(physical_gpu=card,total_tokens=total,median_seconds=expected,median_packet_seconds=packets,
            complete_ring_wall_speedup=expected['wall_seconds']['native']/expected['wall_seconds']['candidate'],
            warmed_compile_variants=entry['compiled_loaded_variants_before'][0]))
expected=[(card,total) for card in plan['devices'] for total in plan['lengths']]
assert seen==expected[:len(seen)]
if r['complete']:
    assert r['passed'] and seen==expected
else:
    assert r['early_cost_rejected'] and len(seen) in (2,8)
    assert all(c['complete_ring_wall_speedup']<.95 for c in cases[-2:])
complete_cards=[card for card in plan['devices'] if sum(c['physical_gpu']==card for c in cases)==6]
out=A/'local_range_fresh_restart_operation_readout_v2.json'
d=dict(schema='large_sft_local_range_online_operation_readout_v1',fresh_capture=ref(D/'worker/capture/result.json'),controller=ref(D/'worker/result.json'),source=ref(source),job=ref(D/'job.json'),receipt=ref(D/'receipt.json'),result=ref(D/'worker/screen/result.json'),
    complete=r['complete'],complete_physical_GPUs=complete_cards,all_tested_centered_full_range_words_exact=True,
    all_tested_ring_visits_and_no_timed_compilation_passed=True,FP64_forward=FP64,cases=cases,early_cost_rejected=r.get('early_cost_rejected',False),
    worker_seconds=r['seconds'],peak_CPU_RSS_bytes=r['peak_CPU_RSS_bytes'],peak_GPU_reserved_bytes=r['peak_GPU_reserved_bytes'],
    scope='CURRENTproductionlocalrangeconstructor/KVringnativevscenteredonline rangeFWD, actualretainedlayer0QKVrebuiltoriginalstrides. Sixprefixnaturalshapeproxies fromoneactual32212document, zeroSFTcredit. Same32publish/copy/windowgather/cursor/version calls eacharm. FullBF16wordcorrespondencetofixed-arithmetic oldcenteredfullreference, freshFP64Yall32heads/11positions/alllegalkeys onactual32212, singletonfirstquery/zeroV. Originalfinite/L2/excess/outlier gatesunchanged. No backwardchanged ornewbackwardFP64claim. Sevenbalancedpairedwholevisits andpacketGPUevents, warmkernelmodulecountsunchanged. Finiteoperationcostonly, no model/stagefit/sustained/trainingqualityadmission. Oldtrajectoryfailurestaysdiagnosticunderuserpolicy; matchedqualityacrossseedsstillrequired.',
    decision='Use measured current-ring packet service deltas once inoriginalfullDAG. Positiveisolatedgain neverqualifiesMFU. Closeclearlyslower testedprefixes without extrapolatinguntestedcards; requirebudget andactualstage/quality beforemodel.',model_admitted=False,MFU_qualified=False,training_quality_qualified=False)
assert resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024<=4*2**30
with out.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(output=ref(out),complete=d['complete'],FP64=FP64,costs=[{k:v for k,v in c.items() if k!='median_packet_seconds'} for c in cases],worker_seconds=r['seconds'])))
