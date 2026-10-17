import datetime,hashlib,json,pathlib,shutil,subprocess,sys
root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe');perf=root/'benchmarks/training_perf';art=pathlib.Path('/alex/gemma_swe_artifacts/adk_inference_20m_20261016');d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016/preparation';q=root/'benchmarks/results/training_perf/gpu_queue';sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
sys.path.insert(0,str(perf));from inference_mirage_functional import full_contract
original=art/'preparation/qwen_mirage_functional_shard02_v2_UNADMITTED_job.json';job=json.loads(original.read_text());specpath=perf/'research/inference_mirage_qwen_functional_20261016_v2.json';spec=json.loads(specpath.read_text());full_contract(spec)
assert spec['shards']==32 and spec['seeds']==[42,43] and spec['engine_config']['enforce_eager'] and not spec['engine_config']['enable_prefix_caching']
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
assert not(q/'jobs'/job['label']).exists()
api=d/'qwen_eager_api_matched_closed_audit_v1.json';native=d/'qwen_native_eager_config_closed_audit_v1.json';audit=json.loads(api.read_text());fresh=json.loads(native.read_text())
assert audit['completed'] and audit['eager_API_matched_screen_passed'] and audit['positive_gain_in_all_policies'] and audit['actual_input_audited_states']==96 and fresh['eager_fresh_engine_first_token_passed']
assert all(row['original_loaded_weight_and_scale_hash_match'] and row['native_BF16_bit_identical'] and row['CPU_F64_relative_l2']<=.01 and row['CPU_F64_max_error_over_reference_rms']<=.1 for row in audit['actual_inputs'])
previous=[json.loads((d/name).read_text()) for name in ['qwen_functional_shard00_v2_closed_audit_v2.json','qwen_functional_shard01_v2_closed_audit_v1.json']]
assert all(row['shard_complete'] and row['shard_paired_no_regression'] and row['exact_token_pairs']==row['paired_examples'] and not row['native_correct_candidate_incorrect'] for row in previous)
image=subprocess.check_output(['docker','image','inspect','-f','{{.Id}}',spec['image_id']],text=True).strip();assert image==spec['image_id']
mean=sum(r['queue_wall_seconds'] for r in previous)/2
cost=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),scope='Unchanged original eager/APCoff functional policy; stable eager API serving now also passes162matched responses. Default compiled serving remains unqualified; no implicit promotion to it.',
 prior_shards=[r['shard'] for r in previous],prior_pairs_reused=sum(r['paired_examples'] for r in previous),next_shard=2,full_shards=32,
 observed_prior_shard_wall_seconds=[r['queue_wall_seconds'] for r in previous],estimated_remaining_30_shards_hours=30*mean/3600,
 authorized_quality_policy='Full1319GSM8K/164HumanEval/18retrieval; sampled42/43, xhigh/MTP4/originalFP8/FP32SSM/BF16KV, naturalEOS<=8192within32K, originalB6math/code/B1retrieval andno native-correct losses. No corpus/cap/seed/threshold change;600s performance windows do not shorten quality.',
 why_cheaper_evidence_is_insufficient='Actual96operation weight/nativeBF16/FP64 checks and162fixed128-token API responses pass, but cannot substitute for full natural-stop functional coverage. Reuse original two successful shards/caches; only one next bounded shard admitted and audited before further work.')
proof=d/'qwen_functional_shard02_stable_eager_admission_v1.json';proof.write_text(json.dumps(cost,indent=2)+'\n')
oldcopy=d/original.name
if oldcopy.exists():assert sha(oldcopy)==sha(original)
else:shutil.copyfile(original,oldcopy)
script=d/pathlib.Path(__file__).name;shutil.copyfile(pathlib.Path(__file__),script)
for p in (api,native,proof,oldcopy,script):job['source_sha256'][str(p)]=sha(p)
job['decision']='Admit ONLY original fullfunctional shard02 after selecting explicit stableEAGER configuration for32K qualification: twofreshnativeAPIengines bitmatch and sameengineAPI native/Mirage/native162responses passfrozengates, positive7.93/8.31/8.14%matched gains, actual96states wholeoriginalweights/scalesSHA/nativeBF16/independentcheckpointF64 pass. Original defaultcompiledscreen remainsfailed; oldUNADMITTEDmanifest requiringcompiledpass preserved, notusedunchanged. This admission advances ORIGINAL eager/APCoff fullfunctionalpolicy, notcompiledproduction. Original v2spec/engine/bundle/source22pins/datasets/allseeds/naturalcaps/batchgrouping/shardindices unchanged; reuse196exactpairsfromshards0/1 andvalidreadablecompilerseed. Fullremaining30shards estimated12.3hours from1377-1572s observedcost; nextoneonly23-26min expected,7200squeuebound/6900sinner/6960parentfinallyDocker cleanup22CPU195GiB/16CPU64GiB. No fullcorpusapproval frompartials andnopromotions; nextadmissionrequiresclosedshardaudit/no native-correct loss.600sperformancewindowsdonotshortenquality. All0-5exclusive/exclude6; originalcache/input/results/sourcebytes preserved.'
for name,digest in job['source_sha256'].items():assert sha(pathlib.Path(name))==digest,name
state=json.loads(subprocess.check_output(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'status'],cwd=root,text=True));assert not state['sensing_error']
manifest=art/'preparation/qwen_mirage_functional_shard02_v2_STABLE_EAGER_ADMITTED_job.json';manifest.write_text(json.dumps(job,indent=2)+'\n')
subprocess.run(['uv','run','--no-project','--python','benchmarks/.venv/bin/python',str(perf/'gpu_queue.py'),'enqueue',str(manifest)],cwd=root,check=True)
ready=next(p for p in (q/'ready').glob('*.json') if json.loads(p.read_text())['label']==job['label']);ready.rename(ready.with_name('0-a25-'+job['label']+'.json'));shutil.copyfile(manifest,d/manifest.name)
print(json.dumps(dict(admitted=job['label'],after_current_job=state['running'],next_shard=2,prior_pairs_reused=cost['prior_pairs_reused'],estimated_remaining_hours=cost['estimated_remaining_30_shards_hours'],timeout_seconds=job['timeout_seconds'],source_files=len(job['source_sha256']))))
