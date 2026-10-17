import datetime
import hashlib
import json
import pathlib
import subprocess

root=pathlib.Path('/home/kd/Desktop/proj/gemma_swe')
d=root/'benchmarks/inference_records/performance/adk_inference_20m_20261016'
prep=d/'preparation'
queue=root/'benchmarks/results/training_perf/gpu_queue'
read=lambda p:json.loads(p.read_text())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
status=json.loads(subprocess.check_output([str(root/'benchmarks/.venv/bin/python'),str(root/'benchmarks/training_perf/gpu_queue.py'),'status']))
checked=[]
for label in status['running']+status['pending']:
    if not label.startswith('adk-'):continue
    job=queue/'jobs'/label/'job.json'
    pins=read(job)['source_sha256']
    for p,h in pins.items():assert sha(pathlib.Path(p))==h,p
    checked.append(dict(job=label,sources=len(pins),confirmed_live=label in status['running']))
assert status['excluded_indices']==[6]
closure=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),running=status['running'],checked_inference_jobs=checked,sources_unchanged=True,physical_GPU6_excluded=True,accepted_optimizations=[],prior_goal_turn='Progress: full nativeB1 quality running, E2B bounded known-loss canary prepared, Qwen08 automatic successor; no impasse.')
(prep/'live_pending_source_closure_20261016_v12.json').write_text(json.dumps(closure,indent=2)+'\n')
paths=[];audits=[];bindings=[]
for i in range(8):
    a=prep/f'qwen_functional_shard{i:02}_v2_closed_audit_v{2 if i==0 else 1}.json'
    b=prep/f'qwen_functional_shard{i:02}_independent_inputs_audit_v{1 if i<3 else 2}.json'
    ar,br=read(a),read(b)
    assert ar['shard']==br['shard']==i and ar['shard_complete'] and ar['shard_paired_no_regression']
    assert ar['paired_examples']==ar['exact_token_pairs'] and not ar['native_correct_candidate_incorrect']
    assert br['completed'] and ar['actual_input_audited_states']==br['actual_active_bindings']
    paths.extend([a,b]);audits.append(ar);bindings.append(br)
progress=dict(closed_shards=list(range(8)),total_shards=32,exact_pairs=sum(a['exact_token_pairs'] for a in audits),native_correct_candidate_incorrect=[],independently_checkpoint_audited_active_binding_snapshots=sum(b['actual_active_bindings'] for b in bindings),full_corpus_qualified=False,scope='Eight frozen complete shards; all actual active inputs independently checked. Original corpus/seeds/caps/grouping/generator/bundle preserved; duplicate CPU rechecks not counted twice. No partial promotion.',promoted=False,source_sha256={str(p):sha(p) for p in paths})
assert (progress['exact_pairs'],progress['independently_checkpoint_audited_active_binding_snapshots'])==(774,768)
(prep/'32k_progress_closed_20261016_v12.json').write_text(json.dumps(progress,indent=2)+'\n')
campaign=read(d/'campaign.json')
campaign['closed_qwen_quality_progress']={k:v for k,v in progress.items() if k not in ('source_sha256','promoted')}
campaign['remaining_qwen_quality_estimate']=dict(closed_shards=8,total_shards=32,remaining_estimated_hours=sum(a['queue_wall_seconds'] for a in audits)/8*24/3600,scope='Estimate from eight closed actual GPU job wall times; natural stopping unchanged and cost varies. Performance windows remain600s.')
follow=campaign['qwen_bounded_quality_continuation']
follow.update(status='CPU cycles03 through07 closed/pass; only nextGPU08/CPU08 automatically admitted.',job='adk-qwen-32k-functional-audit-shard07-20261016-v1',last_completed_audit='adk-qwen-32k-functional-audit-shard07-20261016-v1',next_GPU='adk-qwen-32k-mirage-functional-shard08-native030-20261016-v2',next_CPU='adk-qwen-32k-functional-audit-shard08-20261016-v1')
campaign['next_qwen_functional_shard_admitted']=str(queue/'jobs/adk-qwen-32k-functional-audit-shard07-20261016-v1/worker/next_generation_job.json')
campaign['31b_native_B1_functional']=dict(status='running; both short gates independently passed; full coverage pending',job='adk-31b-32k-b1-api-functional-native030-20261016-v1',closed_prefix_audit='preparation/31b_b1_closed_prefix_audit_v1.json',history_responses=37,canary_responses=24,full_examples_required=1501,full_quality_qualified=False,scope='Native originalPP6 single in-flight policy only. OriginalB6 failure retained. No Mirage, final600s or full three-model qualification.')
campaign['e2b_eager_known_canary']=dict(status='pending; CPU checked; at most12 responses',job='adk-e2b-32k-eager-known-canary-native030-20261016-v1',CPU_proof='preparation/e2b_eager_known_canary_controller_CPU_v1.json',runtime_source_CPU_proof='preparation/e2b_eager_known_runtime_source_CPU_v1.json',quality_qualified=False,scope='OriginalBF16/engine42/.8 memory plus native eager, one sticky request per GPU. Six known-loss companions include85 and408. Actual denseDP UUID mapping required; fail first regression. No automatic full quality run.')
campaign['31b_PP6_selected_softcap']=dict(status='CPU prepared; UNADMITTED',CPU_proof='preparation/31b_pp6_softcap_worker_CPU_v1.json',runtime_manifest='preparation/31b_pp6_softcap_runtime_v1_UNADMITTED.json',full_persistent_megakernel=False,full_quality_qualified=False,scope='Same already-qualified exactBF16 softcap library only. New PP6 model integration/toggling/speed/quality remain untested. Native full1501 baseline must qualify first.')
campaign['previous_goal_turn']='Progress: Qwen07 closed/audited (8/32,774 exactpairs,768 inputbindings);31B B1 originalfullquality in progress after37history/24canary gates; E2B eager known-loss bounded screen pending. Final windows600s, all original functional/precision/xhigh/MTP4 requirements unchanged. No optimization promoted.'
campaign['latest_source_closure']='preparation/live_pending_source_closure_20261016_v12.json'
(d/'campaign.json').write_text(json.dumps(campaign,indent=2)+'\n')
readme=d/'README.md';text=readme.read_text()
start=text.index('The first seven closed Qwen shards')
end=text.index(' Selecting eager serving',start)
replacement='The first eight closed Qwen shards pass **774 native/Mirage output pairs exactly**, with no paired losses. All768 active binding snapshots pass original whole weight/scale hashes, complete native BF16 output bits and unchanged FP64 error limits; [the newest shard07 audit](preparation/qwen_functional_shard07_v2_closed_audit_v1.json) has94 pairs and [96 actual input bindings](preparation/qwen_functional_shard07_independent_inputs_audit_v2.json). Duplicate CPU revalidation is not counted twice. Closed job times are1,572/1,377/836/1,926/1,506/721/842/1,400seconds. **Only eight of32 shards are closed and audited.** Remaining cost varies with natural stopping; each admission requires the preceding audit. The [latest CPU continuation](qwen_functional_audit_shard07_v1/queue/worker/completion.json) passes and admits onlyGPU08 plus its CPU auditor.'
text=text[:start]+replacement+text[end:]
anchor='The next milestone is a selected32K configuration'
position=text.index(anchor)
new='The native31B single-request policy has passed its37-response growing-history screen and24-response original-companion canary; the [independent closed-prefix audit](preparation/31b_b1_closed_prefix_audit_v1.json) retains exact output/logprob/cache/UUID evidence. Its unchanged1,501-case check is running; partial coverage is not qualification. The earlier B6 API failure stays rejected. E2B has a bounded eager/engine42 known-loss screen queued after that run, with [CPU controller checks](preparation/e2b_eager_known_canary_controller_CPU_v1.json) and [host/image routing-source comparison](preparation/e2b_eager_known_runtime_source_CPU_v1.json) completed. It generates at most12 responses and stops at the first loss. The [PP6 softcap runtime](preparation/31b_pp6_softcap_runtime_v1_UNADMITTED.json) is CPU prepared only and remains unadmitted until the native full baseline qualifies. It contains the selected exact-BF16 softcap, not a full persistent model megakernel.\n\n'
text=text[:position]+new+text[position:];readme.write_text(text)
print(json.dumps(dict(source_closure=checked,closed_shards=8,exact_pairs=774,active_binding_snapshots=768,remaining_Qwen_hours_estimate=campaign['remaining_qwen_quality_estimate']['remaining_estimated_hours'])))
