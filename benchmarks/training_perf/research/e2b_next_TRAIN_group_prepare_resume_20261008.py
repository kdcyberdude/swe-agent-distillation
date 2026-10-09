"""Seal held original task7 resident-six collection and CPU readout; no dispatch."""
import copy
import hashlib
import json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]

def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def link(p):return {'path':str(p),'sha256':sha(p)}
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')

spec=HERE/'e2b-next-TRAIN-group-resume-20261008-prespec-v1.json';reset=read(HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json')
oldfile=HERE/'e2b-graph-cycle-resume-pending5-resume-20261008-preparation-v1.json';old=read(oldfile)
worker=HERE/'e2b_next_TRAIN_collector_resume_20261008.py';reader=HERE/'e2b_next_TRAIN_collector_readout_resume_20261008.py';proof=HERE/'e2b-next-TRAIN-group-resume-20261008-CPU-proof-v1.json'
files=[worker,reader,proof,spec,HERE/'e2b_next_TRAIN_group_resume_20261008.py',HERE/'e2b_next_TRAIN_episode_resume_20261008.py',
    HERE/'e2b_next_TRAIN_group_prespec_resume_20261008.py',HERE/'e2b_next_TRAIN_group_CPU_proof_resume_20261008.py',Path(__file__),
    HERE/'e2b-next-TRAIN-group-resume-20261008-episode-source-seams-v1.json',HERE/'e2b-next-TRAIN-group-resume-20261008-snapshot-reset-evidence-v1.json',
    Path(reset['primary_upstream']['path']),Path(reset['snapshot']['path']),ROOT/'benchmarks/task_ids.json',
    ROOT/'grpo_workstation_lab/configs/evaluation_contract_family_partition_v3.json',ROOT/'data/tasks.jsonl',oldfile,
    HERE/'e2b_graph_cycle_resume_pending5_collector_readout_resume_20261008.py']
sources={**old['source_sha256'],**{str(p):sha(p) for p in files}}
packet=copy.deepcopy(old['packet']);packet.update(task_id='fastapi_13786',cycle_id='E2BTRAIN7_FASTAPI13786_OCT08_GROUP0',source_sha256=sources)
packet['identity']['snapshot_sha256']=reset['snapshot']['sha256']
prep={'schema':'e2b_next_TRAIN_resident_K6_collector_preparation_v1','dispatch_admitted':False,'default_off':True,
    'worker':str(worker),'worker_sha256':sha(worker),'packet':packet,'source_sha256':sources,'prespec':link(spec),
    'prospective_reader':link(reader),'CPU_source_proof':link(proof),'selected_task':{'task_number':7,'instance_id':'fastapi_13786'},
    'planned_indices':list(range(6)),'original_seeds':list(range(731731,731737)),
    'old_completed_group':read(spec)['original_completed_group'],'old_group_zero_variance_skip_required':True,
    'learner8192_guard_unchanged':True,'no_prior_records_as_new_group':True,'collector_only':True,
    'objective_or_sampling_arithmetic_changed':False,'all6_new_actual_epoch_required':True,'variance_assumption':False,
    'optimizer_or_fullcycle_or_quality_admitted':False,'automatic_promotion':False,
    'decision':'Collect deterministic next protected SMALL TRAIN#7 complete real K6 using one resident initial graphactor and alloriginal120s/8steps/512token/mask/q/grader limits. Mixed genuine rewards may unlock a later separately admitted original learner; uniformrewards skip unchanged.',
    'hold_reason':'Root exactsource/resource/liveowners/leases and prospective CPU readout admission required before actor. Existing task5 allzero remains closedonce; no oldepisode rerun/rewardrepair.',
    'resources':{'GPUs':[0],'UUIDs':['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'],'CPU_threads':5,'worker_threads':2,'host_RAM_GiB':64,
        'GPU_added_cap_MiB':30000,'parent_seconds':1200,'controller_seconds':1290,'queue_seconds':1320},
    'worstcase_cost':'Sixcollector hard120s =720s plus originalparent admittedstartup/capture/ownedcleanup within1200s; controller1290/external1320 unchanged. Deadline remainsfailclosed, not a guaranteed sixgradedattempts.',
    'source_closure_scope':'Original frozen340-parent/math/source qualification corpus plus newtask/selector/reset/collector/reader/proofs exactpins. Oldclosedcontrols retained as qualification lineage only; no fake newtask/current-epoch rebinding.'}
pfile=HERE/'e2b-next-TRAIN-group-resume-20261008-preparation-v1.json';write(pfile,prep)
manifest={'label':'e2b_next_TRAIN7_K6_collectors_resume_20261008_gpu0_v2','kind':'diagnostic','diagnostic_timing':True,
    'dispatch_allowed':False,'default_off':True,'hold_reason':prep['hold_reason'],'decision':prep['decision'],
    'command':[str(ROOT/'benchmarks/.venv/bin/python'),str(worker),'--plan',str(HERE/'e2b-next-TRAIN-group-resume-20261008-admitted-plan-v2.json'),'--output','{output}','--run'],
    'gpus':[0],'cpu_threads':5,'worker_threads':2,'max_ram_gib':64,'timeout_seconds':1320,'max_gpu_memory_mib':{'0':30000},'environment':{},
    'source_sha256':{**sources,str(pfile):sha(pfile)}}
write(HERE/'e2b-next-TRAIN-group-resume-20261008-manifest-preparation-v1.json',manifest)
cpu={'schema':'e2b_next_TRAIN_group_CPU_readout_preparation_v1','dispatch_admitted':False,'default_off':True,
    'reader':str(reader),'reader_sha256':sha(reader),'CPU_source_proof':link(proof),'prespec':link(spec),'operation':None,
    'expected_job_label':manifest['label'],'hold_reason':'No newtask outputs read; root mustseal actualclosed operation/preparation/manifest/admittedplan/rootmetadata/sourceextras before execution.',
    'operation_schema':{'job':'exactqueuepath','preparation':'pathsha','admitted_plan':'pathsha','manifest':'pathsha',
        'root_source_admission':'pathsha','root_metadata':'EXACT actualnewplanfields','root_sources':'EXACT addedsourcepins excludingownheldpreparation'},
    'cost_limit':{'CPU_threads':1,'RAM_bytes':2*2**30,'worker_seconds':110,'external_seconds':120},
    'source_sha256':{**sources,str(pfile):sha(pfile)},'no_automatic_optimizer_or_quality_or_perf_admission':True}
cpufile=HERE/'e2b-next-TRAIN-group-readout-resume-20261008-preparation-v1.json';write(cpufile,cpu)
print(json.dumps({'status':'HELD_FROZEN','worker':link(worker),'GPUpreparation':link(pfile),'CPUpreparation':link(cpufile),
    'manifest':link(HERE/'e2b-next-TRAIN-group-resume-20261008-manifest-preparation-v1.json'),'sourcepins':len(sources),'proof':link(proof)}))
