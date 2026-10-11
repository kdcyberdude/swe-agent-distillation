"""Create only this held source packet; no authority or actor action."""
import copy
import hashlib
import json
from pathlib import Path

ROOT=Path('/home/kd/Desktop/proj/gemma_swe');H=ROOT/'benchmarks/training_perf/research'
P='grpo31-native-M2-warmup-recovery-resume-20261011-'
OLD='grpo31-original-M1-request-schema-recovery-resume-20261011-'
CORE='grpo31-original-K6-native-M2-prep-resume-20261011-'
DISPATCH='grpo31-original-M1-request-schema-root-dispatch-prep-resume-20261011-'

def ref(path):
    info=path.stat();assert 0<info.st_size<=2**21 and path==path.resolve() and not path.is_symlink()
    raw=path.read_bytes();assert len(raw)==info.st_size
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())

def write(name,row):
    path=H/(P+name);assert not path.exists() or path.stat().st_mode&0o200
    path.write_text(json.dumps(row,indent=2,sort_keys=True)+'\n');return ref(path)

def main():
    old=json.loads((H/(OLD+'preparation-v1.json')).read_bytes())
    parent=json.loads((H/(OLD+'parent-preparation-v1.json')).read_bytes())
    source=dict(old['source_sha256']);source.update(parent['source_sha256'])
    # Retain the exact frozen failure predecessor and its complete imported closure.
    for name in ('preparation-v1.json','parent-preparation-v1.json','dispatch-preparation-v1.json'):
        path=H/('grpo31-original-K6-native-M2-actor-prep-resume-20261011-'+name);row=json.loads(path.read_bytes());source.update(row['source_sha256']);r=ref(path);source[str(path.relative_to(ROOT))]=r['sha256']
    # Preserve the full frozen import-order predecessor source closure.
    for name in ('preparation-v1.json','parent-preparation-v1.json','dispatch-preparation-v1.json'):
        path=H/('grpo31-native-M2-import-order-recovery-resume-20261011-'+name);row=json.loads(path.read_bytes());source.update(row['source_sha256']);r=ref(path);source[str(path.relative_to(ROOT))]=r['sha256']
    packet={}
    for name in ('candidate-v1.py','runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','wrapper-v1.py','prepare-v1.py','proof-v1.py','guide-v1.md'):
        if (H/(P+name)).exists():
            packet[name]=ref(H/(P+name));source[str((H/(P+name)).relative_to(ROOT))]=packet[name]['sha256']
    for prefix,names in ((CORE,('candidate-v1.py','worker-v1.py','capacity-v1.py','capacity-v1.json','operands-v1.json','first-record-0-v1.json','first-record-1-v1.json','proof-v1.py','proof-v1.json','evidence-map-v1.json','preparation-v1.json','guide-v1.md')),(OLD,('preparation-v1.json','parent-preparation-v1.json')),(DISPATCH,('helper-v1.py','wrapper-v1.py','proof-v1.py','preparation-v1.json'))):
        for name in names:
            r=ref(H/(prefix+name));source[str(Path(r['path']).relative_to(ROOT))]=r['sha256']
    proof=ref(H/(P+'proof-v1.json')) if (H/(P+'proof-v1.json')).exists() else None
    if proof is not None:
        row=json.loads((H/(P+'proof-v1.json')).read_bytes());assert row['passed'] is True
        if any(Path(value['path']).name.startswith(P) and value['sha256']!=ref(Path(value['path']))['sha256'] for value in row['source_pins'].values()):proof=None
    if proof is not None:
        for value in row['source_pins'].values():
            key=str(Path(value['path']).relative_to(ROOT));assert key not in source or source[key]==value['sha256'];source[key]=value['sha256']
        source[str((H/(P+'proof-v1.json')).relative_to(ROOT))]=proof['sha256']
    held=['Fresh independent source/parent/queue review and startup/runtime/parent authority','Current model/native DSO full identities under original source guards','Actual native import/fullgraph cache fit and simultaneous rows','Per-request native RNG/density/terminal closure','Batched numerical, matching actor performance, learner/reward and full original K6 cycle']
    limits=dict(child_CPU_threads=2,child_RAM_GiB=49,parent_CPU_threads=1,parent_RAM_GiB=1,child_wall_seconds=180,parent_wall_seconds=280,queue_wall_seconds=300,original_timeout_stop_seconds=90,GPU_indices=[0],GPU_UUIDs=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'],artifact_GiB=16)
    prep=dict(schema='grpo31_private_actor_startup_preparation_v1',default_off=True,source_proof_passed=proof is not None,dispatch_ready=False,packet=packet,source_sha256=source,source_count=len(source),future_root_resource_envelope=limits,predecessor_private_preparation=ref(H/(OLD+'preparation-v1.json')),M2_function_preparation=ref(H/(CORE+'preparation-v1.json')),source_proof=proof,remaining_holds=held,qualification=dict(actual_fit=False,numerical=False,actor_gain=False,whole_cycle=False),startup_admission_template=copy.deepcopy(old['startup_admission_template']))
    prep['warmup_predecessor_private_preparation']=ref(H/('grpo31-native-M2-import-order-recovery-resume-20261011-preparation-v1.json'))
    prep['native_warmup_protocol']=dict(native_ids=['_warmup_0_','_warmup_1_'],native_prompt=[0,1],native_sampling_params='Exact installed SamplingParams.for_sampler_warmup()',ordered_batches=[['_warmup_0_','_warmup_1_']]*3+[['_warmup_0_']],finish_after_batches=4,external_ACTING_requires_successful_both_ID_drain=True,private_compiled_helper_provenance=True,actual_native_warmup_passed=False)
    prep['startup_admission_template']['private_preparation']='EXACT_NEW_PREPARATION_REF'
    prep['startup_admission_template']['root_runtime_limits']=limits
    prep['startup_admission_template']['native_M2']=dict(original_K6_indices=[0,1],seeds=[2026092900,2026092901],max_num_seqs=2,KV_pool_bytes=4831838208,max_model_len=32768,single_M1_observer_disabled=True)
    prep['M2_runtime_admission_template']=dict(schema='grpo31_original_K6_native_M2_runtime_admission_v1',root_authorized_once=True,source_review_passed=True,diagnostic_only=True,policy_version='base',actor_manifest_path='ROOT/experiments/FRESH_ID/manifest.json',startup_admission='EXACT_FRESH_STARTUP_REF',private_preparation='EXACT_NEW_PREPARATION_REF',operands=ref(H/(CORE+'operands-v1.json')),indices=[0,1],seeds=[2026092900,2026092901],POST_attempts_per_index=1,POST_retries=0,request_wall_seconds=30,single_M1_observer_disabled=True,original_completion_cap=2048,native_KV_pool_bytes=4831838208,native_max_model_len=32768,actual_fit_qualified=False,whole_GRPO_cycle_qualified=False)
    private_ref=write('preparation-v1.json',prep)
    pprep={k:copy.deepcopy(parent[k]) for k in ('schema','authority_preparation','root_current_boot_authority_review','native_library_hash','future_root_parent_permit','future_root_lease_authority')}
    pprep.update(default_off=True,source_proof_passed=proof is not None,dispatch_ready=False,packet=packet,private_assembly_preparation=private_ref,source_sha256=source,source_count=len(source),future_root_resource_limits=limits,source_proof=proof,remaining_holds=held)
    pprep['future_root_parent_permit']['parent_preparation']='EXACT_NEW_PARENT_PREPARATION_REF'
    pprep['future_root_parent_permit']['resource_limits']=limits
    pprep['future_root_parent_permit']['child_CPU_affinity']=[0,1];pprep['future_root_parent_permit']['parent_CPU_affinity']=2
    parent_ref=write('parent-preparation-v1.json',pprep)
    original=(H/(DISPATCH+'helper-v1.py')).read_text()
    transformed=original.replace(DISPATCH,P).replace(OLD,P).replace("PREPARATION=HERE/(PREFIX+'preparation-v1.json')","PREPARATION=HERE/(PREFIX+'dispatch-preparation-v1.json')")
    transformed=transformed.replace('0f80cfdca25d6fc59895e721e367ceb59bec04de424e77588e1f33062af7a9ad',packet['assembly-v1.py']['sha256']).replace('0b84dcff046fb6f89736d9a8b1dda8a847d777e8792ebe374594e02057422e8b',parent_ref['sha256']).replace("bytes=79738,sha256='646ecc62a95c9b4e1c8e1f130ff59e5ad8aa6e79e8a315705d58f1e07699bf45'",'bytes='+str(private_ref['bytes'])+",sha256='"+private_ref['sha256']+"'")
    transformed=transformed.replace("grpo31_original_M1_root_dispatch_source_preparation_v1","grpo31_original_K6_native_M2_root_dispatch_source_preparation_v1").replace("result['original_M1_runtime']['admission']","result['original_native_M2']['admission']")
    helper=H/(P+'helper-v1.py');assert not helper.exists() or helper.stat().st_mode&0o200;helper.write_text(transformed)
    source=dict(source)
    for r in (private_ref,parent_ref,ref(helper)):source[str(Path(r['path']).relative_to(ROOT))]=r['sha256']
    write('dispatch-preparation-v1.json',dict(schema='grpo31_original_K6_native_M2_root_dispatch_source_preparation_v1',default_off=True,source_proof_passed=proof is not None,dispatch_ready=False,runtime_parent_preparation=parent_ref,private_preparation=private_ref,helper=ref(helper),wrapper=packet['wrapper-v1.py'],source_sha256=source,source_count=len(source),source_proof=proof,remaining_holds=held))

if __name__=='__main__':main()
