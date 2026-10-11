"""Source-only create-only preparation. Does not issue authority or queue jobs."""
import copy,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
P='grpo31-native-TP2-peer-runtime-readout-resume-20261011-'
OLD='grpo31-native-TP2-peer-probe-queue-output-recovery-resume-20261011-'

def ref(path):
    raw=path.read_bytes();return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def build():
    prior_path=H/(OLD+'preparation-v5.json');prior_ref=ref(prior_path)
    assert prior_ref['bytes']==26523 and prior_ref['sha256']=='56f0dfd0f49e6a1ed74a93e258bca866981c7ae077527d0a391496abf0dab047'
    prior=json.loads(prior_path.read_bytes());d=copy.deepcopy(prior)
    paths=[prior_path,H/(OLD+'launch-v2.py'),H/'grpo31-native-TP2-peer-probe-memory-root-resume-20261011-assemble-v1.py']+[H/(P+s) for s in ('reader-v1.py','result-v1.json','cost-v1.json','latency-worker-v1.py','latency-cost-v1.json','latency-proof-v1.py','latency-proof-v1.json','latency-guide-v1.md','latency-prepare-v1.py','latency-assemble-v1.py')]
    for path in paths:
        item=ref(path);d['source_sha256'][item.pop('path')]=item
    assert len(d['source_sha256'])==79 and sum(x['bytes'] for x in d['source_sha256'].values())<32*1024**2
    d['schema']='grpo31_native_TP2_matched_latency_preparation_v1'
    d['job_label']='grpo31_native_TP2_collective_latency_resume_20261011_v1'
    worker=H/(P+'latency-worker-v1.py')
    d['future_command']=[str(worker) if x==str(H/(OLD+'worker-v5.py')) else x for x in prior['future_command']]
    d['original_source_preparation']=prior_ref
    d['latency_proof']=ref(H/(P+'latency-proof-v1.json'))
    d['retained_actual_native_correctness']=ref(H/(P+'result-v1.json'))
    d['future_operation_cost']=ref(H/(P+'latency-cost-v1.json'))
    d['worker']=ref(worker);d['launcher']=ref(H/(OLD+'launch-v2.py'));d['assembly_helper']=ref(H/(P+'latency-assemble-v1.py'))
    d['cases']['timing']=dict(warmups_per_mode=10,repetitions_per_mode=30,modes=['eager','graph'],input_epochs=list(range(8,88)),local_CUDA_events=True,corresponding_independent_rank_duration_max=True,input_reference_and_startup_outside_event_interval=True,CPU_operand_transport=False)
    d['cases']['comparison']='Same dtype/shape/epochs native selected dispatcher vs direct PyNccl; explicit IPC CUSTOM control only for rows1/2. Actual observed backend required; optional unqualified backend rejects.'
    d['hypothetical_120_collectives']='120 multiplied by median rank-max same-shape duration; only a hypothetical repeated row-reduction cost, excludes attention/GEMM/all other collectives and overlapping execution; no actor speed estimate.'
    d['root_assembly_contract']=dict(independent_review=str(H/(P+'latency-review-v1.json')),required_review_fields=['source_review_passed','blockers','preparation','worker','launcher','reviewed_source_sha256'],source_map_count=79,source_review_requires_full_map=True,command=['/usr/bin/python3',str(H/(P+'latency-assemble-v1.py')),'--build'],reuses_unchanged_launcher=d['launcher'],current_library_stats_and_same_boot_required=True,graphics_owner_5383_must_be_fresh_and_expected=True,root_only_authority_and_queue=True,outputs_prefix=str(H/(P+'latency-root-')))
    d['acceptance']+=['Both independent-rank30sample lists exact finite positive GPU-event durations per mode/case; aligned identical backends and rank-max summaries','Original device+peer joins precede retirement and no extra raw operand host transfer; entire job stays45seconds']
    d['holds']=['Root independent exact79source review and full current source hash pass','Fresh currentboot/library/interpreter four-stat revalidation; retained full hashes reused only unchanged identity','Fresh graphics-owner set and inherited exclusive GPU0/1 leases; unavailable while large diagnostic holds lab EX','Actual timing, numerical checks, native readiness, resource bounds and terminal cleanup','Actor/model/TP2 numerical qualification, fit, wholecycle, quality and gain remain unearned']
    return d

if __name__=='__main__':
    import sys
    if sys.argv[1:]!=['--prepare']:raise SystemExit('DEFAULT_OFF_SOURCE_PREPARATION_REQUIRES_--prepare')
    d=build();path=H/(P+'latency-preparation-v1.json')
    with path.open('x') as f:json.dump(d,f,indent=2,sort_keys=True,allow_nan=False);f.write('\n')
    print(json.dumps(dict(preparation=ref(path),sources=len(d['source_sha256']),source_bytes=sum(x['bytes'] for x in d['source_sha256'].values()))))
