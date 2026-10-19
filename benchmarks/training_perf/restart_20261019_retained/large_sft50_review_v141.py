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
transport_path=A/'fresh_transport_readout_v1.json';transport=read(transport_path)
assert transport['complete'] and transport['passed'] and not transport['model_memory_admitted'] and not transport['MFU_qualified']
def state(label):
    directory=Q/label;result=dict(label=label,prepared_or_enqueued=directory.is_dir())
    for name in ('job.json','receipt.json'):
        p=directory/name
        if p.exists():result[name]=dict(record=ref(p),**({'result':read(p)} if name=='receipt.json' else {}))
    return result
readouts={}
for name in ('fresh_weight_readout_v1.json','fresh_model_readout_v1.json'):
    p=A/name
    if p.exists():readouts[name]=dict(record=ref(p),passed=read(p)['passed'])
d=dict(schema='large_sft_first_principles_review_v141',utc=datetime.now(timezone.utc).isoformat(),source=ref(source),previous=ref(A/'first_principles_review_v140.json'),
    current_goal_turn_classification='progress',goal_status='active',
    user_policy='Oldruntimebytesintentionallyretired;rebuildandcontinuewithoutbackupquestion. PreserveFIFO, downloadedmodels/data andsmallproofs;no31Bfrozenweightexports. Fewerchecks: admission/completionresourceboundariesandquiet60sownreceiptwatchers.',
    source_closure_audit=dict(record=ref(A/'fresh_decoder_supplemental_source_audit_v1.json'),
        finding='18lazy-importeddecoderhelperswerenotintheoldqueuedsourceclosure. Currentbytesmatchcommitsandmtime/committimepredateactualrun;thisissupplementalevidence,notin-processhistoricalsnapshotcapture. NoGPUrerun. Newtransportjobexplicitlypinsall18;freshmodelpreparationtraversesmaintainedimports/literalsourcesandloadedmodules.'),
    initial_program=dict(record=ref(A/'fresh_six_document_program_v1.json'),
        scope='Freshfixed6docprogramusingmeasuredLOCALringFWDplusarbitrary100/135TFdense/global/BWDorderingconstants. Nofabricatedretired4608-sampleprofile,nomodelMFUprojection. Preferslegalphaseorder;16-21KVpagecolors/2-3allocatedcontexts/exacthostslots/CPUblockingdrain1920messages2304computes/twoactualReplayCPUcycles.'),
    transport=dict(readout=ref(transport_path),preflight=ref(A/'fresh_transport_preflight_v1.json'),receipt=ref(Q/'large-sft50-fresh-transport-20261019-v1/receipt.json'),
        completion=ref(A/'fresh_transport_completion_v1.json'),seconds=read(Q/'large-sft50-fresh-transport-20261019-v1/receipt.json')['wall_seconds'],
        memory_backward_prefix_checks=2304,wire_packet_checks=3840,all_word_comparisons_exact=True,
        physical_KV_page_bundles_by_rank=[r['physical_bundles'] for r in transport['memory']],
        all_workers_buffers_handles_and_virtual_reservations_closed=True,default_NCCL_preserved=True,
        scope='Originaltwo-passmemorythenhostrelaywireboundsunchanged;memory-onlyfreshadmissiondoesnotclaimglobaldecoderarithmetic/modelmemory/MFU.'),
    fresh_weight=dict(job=state('large-sft50-fresh-weight-20261019-v1'),preflight=ref(A/'fresh_weight_preflight_v1.json'),
        CPU_geometry=ref(A/'fresh_weight_CPU_geometry_v1.json'),
        scope='Unchanged8-casev3nativeCUDArepack/independentrawdecodedwordcanaryon3then0. CPUinstalledprimaryreference/alltilecoordinates/all65536scalewordstorageinversionpassed. OriginalGPU1GiB/host8GiB/worker120s/queue150s/0updates. Removeonlyretiredfailed-ancestorprerequisite. Prospectiveactualcheckpointprojectiondecode/rawratio<=1.0;noarithmeticchangeorSFTcredit.'),
    full_model_restart=dict(job=state('large-sft50-fresh-model-20261019-v1'),
        preparation_source=ref(H/'restart_20261019_retained/large_sft50_prepare_fresh_model_v1.py'),
        state_at_preparation='DependencygatedautomaticFIFOenqueueafterfreshweightreadoutpasses;doNOTenqueueaduplicate. Preparertoolsession68271;weightwatcher33076PID670611;modelwatcher92537PID681820.',
        source=ref(H/'large_sft_fresh_model.py'),auditor=ref(H/'large_sft_fresh_model_readout.py'),
        scope='Selfcontainedfreshprovisional2updatefit/profileusingmaintainednative31/hostrelay/root3/highglobalPDS/losslesscacheexecutorplusqualifiedLOCALrangeFWD. OriginalTorchBF16-FP32VJPs;optionaltileOFFuntilfreshactualtrainingincomingscanqualifyit. NoancestralJSONfabrication/nofreshglobalFP64orqualityclaim. Collect4608measuredF/Bpacketspansbeforenextschedulingchange.',
        contract='W4A16checkpointheader/inode/bytes/mtimeandall60scalars;seed7/qvLoRArank32/43827200elements/220params/6naturaldocs/192830tokens/2027targets/loss6-2027/AVG6/clip1/AdamW1e-5. Warmupdatefollowedbyexactinitialadapter/Adamresetthen2measuredactualupdates. Nativeinitialnormdiagnosticsforwarm/step1;retiredstep2controlNoneexplicitly,neverinvented. Allfinite/actualupdate/replicaequalityguardsremain.',
        cost=dict(GPU_caps_GiB={'4090':22,'5090':28},external_KV_included=True,Torch_margin_MiB=32,host_GiB=164,host_activation_pool_GiB=132.357421875,
            worker_seconds=720,controller_seconds=780,queue_seconds=810,CPU_threads=26,math_threads_per_rank=2),
        export='Onephysicalhardlinkedadapter/Adamendpointonly;nofrozenweightsexport. Retainneededgradient/profileevidence.'),
    completed_fresh_readouts=readouts,
    CPU_validation=dict(new_unique_checks_this_turn=22,historical_unique_aggregate=1033,
        results=['program5passed0.32s','transportcontroller2passed0.18s','transportreader5passed0.45s','weightprobe3passed1.08s','weightreader2passed0.15s','freshmodel3passed0.29s','freshmodelreader2passed0.28s'],
        aggregate_scope='Historicaluniqueaggregate,notafresh1033-testfullsuite. Noadditionaldistributed/model/GPUrunforCPUreaderissues.'),
    commits=['b1e6fa09da0','ff870a93f01','2307fbb0247','7777f422a77','dd16c550851','71bec693a17'],
    remaining='Freshmodelactualfit/timing;measuredcriticalpathandboundedoptimizationifneeded;fixedFP64/semanticadmissionofbestarithmetic;matchedlongheldoutqualityseeds7/11;continuous600spostwarmMFU/all10windows/commonDRAM-PCIeandboardenergy;wholejobtime-energytoequivalentquality. Historical47.9601percentisretiredshortpilotonly,notfreshorseed/quality/sustainedqualification.',
    MFU_qualified=False,training_quality_qualified=False,goal_completed=False)
out=A/'first_principles_review_v141.json'
with out.open('x') as f:f.write(json.dumps(d,indent=2,allow_nan=False)+'\n')
print(json.dumps(dict(review=ref(out),goal_status='active',transport_passed=True,weight=d['fresh_weight']['job'],model=d['full_model_restart']['job'],readouts=readouts)))
