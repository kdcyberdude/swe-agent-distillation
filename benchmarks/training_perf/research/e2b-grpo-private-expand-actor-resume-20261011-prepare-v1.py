"""Build held source preparation only; never admit or launch an actor."""
import argparse
import hashlib
import json
import os
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='e2b-grpo-private-expand-actor-resume-20261011-'
LIMIT=64*2**20


def require(ok,message):
    if not ok:raise ValueError(message)


def build():
    total=0;pins={}
    def pin(path):
        nonlocal total
        path=Path(path).resolve();size=path.stat().st_size
        require(not path.is_relative_to(ROOT/'models') and not path.is_relative_to(ROOT/'benchmarks/results')
            and path.suffix in ('.py','.json','.md') and size<=16*2**20 and total+size<=LIMIT,'Source preparation read bound')
        raw=path.read_bytes();total+=len(raw);ref=dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest());pins[str(path)]=ref;return raw,ref
    raw,old_ref=pin(HERE/'e2b-decode-graph-actor-resume-20261008-preparation-v2.json');old=json.loads(raw)
    raw,binding_ref=pin(HERE/'e2b-grpo-inference-fused-gemv-lora-resume-20261011-expand-binding-preparation-v1.json');binding=json.loads(raw)
    raw,packet_ref=pin(old['original_eight_request_packet']['path']);packet=json.loads(raw)
    require(packet_ref['sha256']==old['original_eight_request_packet']['sha256'],'Exact retained original actor packet')
    raw,operation_ref=pin(HERE/'e2b-grpo-inference-root-registered-resume-20261011-readout-v1.json');operation=json.loads(raw)
    require(operation_ref['sha256']=='3bd4a993ee6864161ed777b30b39e3cf9c59624b51971fdd8c2c5bad82a4ed40'
        and operation['passed'] and len(operation['cases'])==6,'Earned registered six-shape operation evidence')
    historical={**old['source_sha256'],**{p:r['sha256'] for p,r in binding['source_pins'].items()}}
    source_map=dict(historical);differences=[]
    for path,digest in historical.items():
        if Path(path).suffix!='.py':continue
        raw,ref=pin(path);source_map[path]=ref['sha256']
        if ref['sha256']!=digest:differences.append(dict(path=path,historical_sha256=digest,current_sha256=ref['sha256']))
    for suffix in ('runtime-v1.py','worker-v1.py','prepare-v1.py','proof-v1.py','proof-v1.json','guide-v1.md','cost-v1.json'):
        raw,ref=pin(HERE/(PREFIX+suffix));source_map[ref['path']]=ref['sha256']
    # Named added installed source, never a package glob or model/library scan.
    vllm=ROOT/'benchmarks/.venv/lib/python3.12/site-packages/vllm'
    for relative in ('v1/worker/gpu_worker.py','v1/worker/gpu_model_runner.py','v1/worker/worker_base.py','utils/import_utils.py'):
        raw,ref=pin(vllm/relative);source_map[ref['path']]=ref['sha256']
    for ref in (old_ref,binding_ref,packet_ref,operation_ref):source_map[ref['path']]=ref['sha256']
    source_pins={p:pins[p] for p in source_map if p in pins}
    inherited_unread={p:d for p,d in source_map.items() if p not in pins}
    retained={k:old[k] for k in ('actual_eight_request_readout','retained_HTTP_request','retained_tokenize')}
    entry=str(HERE/(PREFIX+'worker-v1.py'));admitted=str(HERE/(PREFIX+'root-admitted-plan-v1.json'))
    skeleton=dict(schema='e2b_private_registered_expand_actor_pair_plan_v1',dispatch_admitted=False,default_off=True,gpus=[0],
        arms=['native','candidate'],UUID='GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4',budget=old['budget'],pair_external_seconds=480,
        graph_configuration=old['graph_configuration'],source_preparation=None,source_sha256=None,current_root_authority=None,
        original_eight_request_packet=None,graphics_session=None,allowed_external_owners=None,**retained)
    authority=dict(schema='e2b_private_expand_current_boot_root_authority_v1',root_authorized_once=False,source_review_passed=False,
        boot_id=None,source_preparation=None,actor_packet=None,graphics_session=None,allowed_external_owners=None,
        checkpoint_identity=None,full_checkpoint_sha256=packet['full_checkpoint_sha256'],
        adapter=dict(path=packet['initial_adapter']['path'],sha256=packet['identity']['adapter_sha256']),software_source_sha256=source_map,
        current_checkpoint_and_adapter_authority_complete=False,current_GPU0_lease_and_owner_admission_complete=False,
        required_evidence=['matching E2B checkpoint path/full SHA/header SHA/current FD+path stat and boot',
            'matching original nonzero adapter path/full SHA/current FD+path stat',
            'fresh exact graphics process identity/GPU0 owner allowlist/UUID and inherited GPU0 lease FD',
            'current interpreter/backend/native source hashes and independent integration review',
            'original packet inverse only graphics identity and both checkpoint stat bindings'])
    return dict(schema='held_e2b_private_registered_expand_actor_source_preparation_v1',default_off=True,dispatch_allowed=False,root_admitted=False,
        source_sha256=source_map,source_pins=source_pins,inherited_unread_model_and_retained_metadata_pins=inherited_unread,
        current_source_differences_from_historical=differences,all_differences_require_root_source_review=True,
        retained_original_packet=packet_ref,retained_graph_plan=retained,original_graph_preparation=old_ref,
        binding_preparation=binding_ref,registered_operation_readout=operation_ref,registered_actual_operation_metadata=operation['cases'][0]['raw_trial_source'],
        original_contract=dict(identity=packet['identity'],checkpoint_identity=packet['checkpoint_identity'],full_checkpoint_sha256=packet['full_checkpoint_sha256'],
            initial_adapter=packet['initial_adapter'],actor_extra_environment=packet['actor_extra_environment'],seeds=packet['seeds'],
            rollout_budget=packet['rollout_budget'],K=6,normalizer_q_RNG_committed_tokens_original=True,
            current_request='same retained chat0 prompt/tokenization, seed731731, neutral sampling, max512',
            scope='one original ACTING request per arm; no real tool/reward/K6 collection or learner run'),
        runtime_order=['original WorkerWrapperBase resolves this extension before GPUWorker constructor',
            'original passive graph/profile observers then actual frozen arm_before_capture installs a constructor wrapper',
            'actual GPUWorker.init_device selects CUDA/device/distributed/workspace before invoking classic GPUModelRunner',
            'actual SM120 check and immutable registered expand installation precede original classic constructor/profile/capture',
            'original constructor restored in finally; registered CUDA kernel/Library/Punica binding retained until process exit'],
        root_plan_skeleton=skeleton,current_root_authority_skeleton=authority,
        external_owner_record_schema=dict(gpu=0,pid='<actual>',type='G',identity=dict(pid='<actual>',start_ticks='<actual>',UID='<actual>',
            boot_id='<current>',argv_sha256='<actual>',cwd='<actual>',exe='<actual>'),compute_uuids=[]),
        external_owner_scope='Fresh exact GPU0 non-descendant set may be empty. Every sample requires exact proc+compute UUIDs; foreign CUDA on GPU0 rejects. Optional original COMFY excluded-GPU6 predicate remains unchanged.',
        future_command=[str(ROOT/'benchmarks/.venv/bin/python'),entry,'--run','--plan',admitted,'--plan-sha','<exact sealed root plan SHA>', '--output','{output}'],
        queue_proposal=dict(label='e2b_grpo_private_registered_expand_graph1_actor_resume_20261011_gpu0_v1',kind='diagnostic',gpus=[0],
            cpu_threads=3,worker_threads=2,max_ram_gib=50,timeout_seconds=500,max_gpu_memory_mib={'0':30720},
            command=[str(ROOT/'benchmarks/.venv/bin/python'),entry,'--run','--plan',admitted,'--plan-sha','<exact sealed root plan SHA>','--output','{output}'],
            source_sha256=None,prepared_disk_headroom_bytes=4*2**30,artifact_proposal_bytes=512*2**20,
            GPU6_excluded=True,original_active_owner_allowlist='only fresh exact graphics session; root rejects other owners'),
        resource_scope=dict(per_arm_seconds=240,pair_seconds=480,queue_seconds=500,parent_threads=1,actor_threads=2,RAM_GiB=50,
            GPU_added_MiB=30000,actor_ready_seconds=90,request_timeout_seconds=60,cleanup_reserve_seconds=10,
            disk_scope='Root must independently admit free space/artifact budget; no new disk supervisor or trace capture'),
        source_preparation_bytes=total,actual_actor_framework_GPU_model_header_tensor_library_archive_trace_bytes=0,
        holds=['independent source integration review','fresh current-root E2B checkpoint/header/adapter/graphics/interpreter/source authority',
            'fresh GPU0 UUID/owner/lease/port/cpu/RAM/disk admission and sealed root plan/manifest',
            'actual full classic constructor/profile/capture and eligible private operation on represented actor inputs',
            'actual original request/q/normalizer/RNG/commits/graph replay/cleanup witnesses',
            'matched whole actor gain; genuine learner/completecycle/quality'],
        actual_full_constructor=False,actual_actor_numerical=False,performance_qualified=False,whole_cycle_qualified=False,quality_qualified=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('--write',action='store_true');a=p.parse_args()
    if not a.write:print(json.dumps(dict(default_off=True,dispatch_allowed=False)));return
    require(os.environ.get('CUDA_VISIBLE_DEVICES')=='' and os.sched_getaffinity(0)=={45},'CPU45 empty CUDA source preparation')
    value=build();path=HERE/(PREFIX+'preparation-v1.json');path.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(json.dumps(dict(path=str(path),sources=len(value['source_sha256']),read_bytes=value['source_preparation_bytes'],historical_source_changes=len(value['current_source_differences_from_historical']),held=True)))


if __name__=='__main__':main()
