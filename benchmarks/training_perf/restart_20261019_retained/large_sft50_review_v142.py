import hashlib,json
from datetime import datetime,timezone
from pathlib import Path
R=Path('/home/kd/Desktop/proj/gemma_swe');H=R/'benchmarks/training_perf';A=R/'benchmarks/results/training_perf/large_sft_mfu40_20261015';Q=A.parent/'gpu_queue/jobs'
def read(p):return json.loads(Path(p).read_text())
def ref(p):
    with Path(p).open('rb') as f:digest=hashlib.file_digest(f,'sha256').hexdigest()
    return dict(path=str(p),sha256=digest)
source=A/'research_sources'/Path(__file__).name
with source.open('xb') as f:f.write(Path(__file__).read_bytes())
weight=read(A/'fresh_weight_readout_v1.json');assert weight['complete'] and weight['native_CUDA_repack_and_BF16_word_semantics_passed']
assert not weight['passed'] and not weight['all_decode_cost_gates_passed']
held=A/'restarted_quality_holdout44_20261019_v1.json';fixture=read(held)
assert len(fixture['examples'])==44 and fixture['global_target_tokens']==2850 and fixture['global_input_tokens']==74311
job=Q/'large-sft50-fresh-model-20261019-v1';assert (job/'job.json').exists()
state={name:ref(job/name) for name in ('job.json','launch.json','receipt.json') if (job/name).exists()}
d=dict(schema='large_sft_first_principles_review_v142',utc=datetime.now(timezone.utc).isoformat(),source=ref(source),previous=ref(A/'first_principles_review_v141.json'),
    previous_goal_turn_classification='progress',current_goal_turn_classification='progress',goal_status='active',
    weight_canary=dict(readout=ref(A/'fresh_weight_readout_v1.json'),receipt=ref(Q/'large-sft50-fresh-weight-20261019-v1/receipt.json'),
        completion=ref(A/'fresh_weight_completion_v1.json'),seconds=16.94049903600171,
        all8_native_repack_BF16_word_cases_passed=True,all65536scale_storage_words_and_grouped_offsets_exact=True,
        original_standalone_cost_gate_passed=False,unchanged_prospective_ratio_limit=1.0,costs=weight['costs'],
        decision='Retainfailedcostgatewithoutrewritingit. Exactprepared-onlystorageisnecessarytofreerawweightmemoryfornative31caches. Fourisolateddecodecostsincrease7-24percent;notakernelspeedupandnotwholemodelfit/service/communicationevidence. Profileoneboundedfullmodelstorage/controlrecipewiththeseactualcostsvisible;doNOTfabricateall_decode_cost_gates_passed=True.'),
    admission_change=dict(source=ref(H/'large_sft_fresh_model.py'),commit='aa87d2a9b20',
        scope='Freshprofile-onlybindingrequirescompleteexactwordproofwithcostgateFalse;actualv3decoderidentityandqueuejobpinsstillchecked. Exactsourceinversechangesonlythecost-admissionassertion,notrawretirement,owners,streamjoins,tables,forwardorVJP. OriginalTorchVJPsremainselected;finite/AVG6/clip/Adamguardsunchanged. Nofresharithmetic/quality/MFUadmission.'),
    preparer_repair=dict(previous_v1=ref(H/'restart_20261019_retained/large_sft50_prepare_fresh_model_v1.py'),
        previous_v2=ref(H/'restart_20261019_retained/large_sft50_prepare_fresh_model_v2.py'),current_v3=ref(H/'restart_20261019_retained/large_sft50_prepare_fresh_model_v3.py'),
        stopped_only_waiting_CPU_v1_pid=678620,reason='Beforeanymodelmanifestexisted,replacesourceclosurewithreferencedlegacybasenameresolution. V2endedontheactualfailedweightcostgate;nomodelGPUworkran. V3explicitlyretainsthatfailureandadmitsscopelimitedfullmodeltradeoffprofiling.',
        CPU_closure_v1=ref(A/'fresh_model_source_closure_CPU_v1.json'),CPU_closure_v2=ref(A/'fresh_model_source_closure_CPU_v2.json'),
        closure='Executetheactualpreparertraversal. Restrictimportindexflatknownruntimedirectoriesratherthanpullingunrelatednestedworkerswithsharedbasenames;967->303checkedsourcepaths. DirectreferencedlegacyPythonfilescanbeincludedoutsideGitallowlist. Requiredlease,owner,optimizer,unusedKV,VJPandNVMLhelperspresent. Thisisstaticpreflight,notruntime-completenesscapture.'),
    fresh_model=dict(state=state,preflight=ref(A/'fresh_model_preflight_v1.json'),plan=ref(A/'large-sft50-fresh-model-20261019-v1.plan.json'),
        enqueued=True,FIFO_preserved=True,preparer_tool_session=62592,preparer_terminal=True,quiet_model_watcher_session=92537,quiet_model_watcher_pid=681820,
        contract='Onewarmreset+2measuredrealupdates/all6natural192830tokens/2027targets/220LoRAparams/rank32/checkpoint60scalars/AVG6/clip1/AdamW1e-5. Same22/28GiBcombinedcaps+32MiBmargin/164GiBhost/132.357421875GiBphysicalhostpools/720worker780controller810queue/26CPU2math/no6. Modelmemory/performanceunknownuntilclosed. Onehardlinkedadapter/Adamendpoint,no31Bfrozenweightexport.'),
    heldout_rebuilt=dict(record=ref(held),source=ref(H/'large_sft_restart_quality_fixture.py'),commit='6139472f7fc',
        examples=44,repositories=23,input_tokens=74311,target_tokens=2850,maximum_context=3102,tokens_and_masks_sha256=fixture['tokens_and_masks_sha256'],
        scope='Evaluationonly:firsteligibleexistingwindowperexternalvalidationinstance. Fulltrain/validationandrestartednatural6separatedbyrecord/instance/normalizedrepository. Source/report/tokenizerhashes/protected129admissionchecked;all44IDs/masksre-tokenized. Originalcohortcountsreproduced;nohistoricalfilebyte-identityclaim. Noprotectedoutcomes/adaptivequalityselection/modelscore/GPUwork.'),
    counters=dict(record=ref(A/'counter_CPU_readiness_v2.json'),original_binary_survived=True,source_and_binary_hashes_match_original_build=True,
        self_test_rejection_cases=21,both_chips_five_native_byte_metrics_single_pass=True,GPU_calls=0,
        reader_fix='AD102usesdram__bytes_read/write;GB202usesdram__bytes_op_read/write. CPUreaderV1failedonAD102names;V2preservesnativenames,reucesself-testandAD102outputs,runsGB202once. NoGPUrerun. Freshleasedhardwarecapture/all6coverage/600scommonwindow/energyremainrequired.'),
    CPU_validation=dict(new_unique_pytest_cases=4,historical_unique_pytest_aggregate=1037,
        results=['heldout2passed0.26s','weight-provenance+changednativebinding3passed2deselected0.29s(2new,1reusedbecausebindingchanged)'],
        additional_checks='Actual44-rowinputrebuild/admission;actualpreparerclosurebodybeforeenqueue;originalC++21rejectionguardsand2offlinechipsingle-passconfigs. Notafresh1037-testsuite.'),
    next='Awaitexactqueuedmodelreceiptviaown60swatcher. Onsuccessaudittwoupdatesand4608actualF/Bpacketspans;fixCPUreaderwithoutrepeatingGPUworkifneeded. Derivecriticalpathfromfreshservicecosts;boundedchanged-candidateonlyifneeded. ThenbestrecipefixedFP64+matchedlongheldoutseeds7/11,continuous600s/alltenwindows/commonDRAM-PCIe/energy,andwholejobtime-energytoequivalentquality. Keepgoalactive;noMFUmilestonebeforethat.',
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
path=A/'first_principles_review_v142.json'
with path.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(path),model_enqueued=True,model_state=state,weight_cost_gate_passed=False,heldout_rebuilt=True,goal_status='active')))
