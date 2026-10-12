"""Create executable private lifecycle source/held PREPs; never issue authority."""
import argparse,ast,copy,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
OLD='grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
P='grpo31-vllm-megakernel-resume-20261011-scheduler-'
def ref(path):
    raw=path.read_bytes();assert 0<len(raw)<=2**21
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
def write(name,value):
    path=H/(P+name);path.write_text(json.dumps(value,indent=2)+'\n' if not isinstance(value,str) else value);return ref(path)
def main():
    a=argparse.ArgumentParser();a.add_argument('--prepare',action='store_true');args=a.parse_args()
    if not args.prepare:print('DEFAULT_OFF_NO_AUTHORITY_OR_DISPATCH');return
    assembly=ref(H/(P+'assembly-v1.py'));parent=ref(H/(P+'parent-v1.py'))
    for name in ('worker-v1.py','site-v1.py'):
        raw=(H/(OLD+name)).read_text()
        changed=raw.replace(OLD,P).replace('fdc3c49c359212b8db13b177556b0b798360002976ed69f44f0756e0bd151dcb',assembly['sha256'])
        assert changed.replace(assembly['sha256'],'fdc3c49c359212b8db13b177556b0b798360002976ed69f44f0756e0bd151dcb').replace(P,OLD)==raw
        write(name,changed)
    raw=(H/(OLD+'wrapper-v1.py')).read_text()
    changed=raw.replace(OLD+'parent-v1.py',P+'parent-v1.py').replace('16174821f695a4af097a220449f30b391216deb11ef448b57048646d732da516',parent['sha256'])
    seam="    gpu_fd = inherited(LAB / 'gpu-leases' / (UUID + '.lock'), 'WRITE')\n"
    uuids=[g['uuid'] for g in json.loads((ROOT/'grpo_workstation_lab/inventory/hardware.json').read_text())['gpus'][:6]]
    after=seam+'    require(plan.get("isolated_queue_GPU_indices") == list(range(6)), "All six cards held for inherited global EX isolation")\n'
    after+='    for gpu_uuid in '+repr(uuids)+':\n        inherited(LAB / "gpu-leases" / (gpu_uuid + ".lock"), "WRITE")\n'
    assert changed.count(seam)==1;changed=changed.replace(seam,after)
    assert changed.replace(after,seam).replace(parent['sha256'],'16174821f695a4af097a220449f30b391216deb11ef448b57048646d732da516').replace(P+'parent-v1.py',OLD+'parent-v1.py')==raw
    controller=write('controller-v1.py',changed)
    # Original parent refers to packet wrapper-v1.py only as a source ref; both
    # keys refer to this one executable controller, avoiding a duplicate launcher.
    new_names=('runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','profile-v1.py','job-prepare-v1.py')
    new_refs={name:ref(H/(P+name)) for name in new_names}
    new_refs['wrapper-v1.py']=controller
    source={str(Path(v['path']).relative_to(ROOT)):v['sha256'] for v in new_refs.values()}
    proof_path=H/(P+'job-proof-v1.json')
    proof=json.loads(proof_path.read_text()) if proof_path.exists() else {}
    proof_passed=proof.get('status')=='PASS' and proof.get('reviewed_new_source_sha256')==source
    original_private=json.loads((H/(OLD+'preparation-v1.json')).read_text())
    private=copy.deepcopy(original_private)
    private['packet'].update(new_refs);private['source_sha256'].update(source)
    env=private['future_root_resource_envelope'];env.update(child_wall_seconds=140,parent_wall_seconds=230,queue_wall_seconds=240)
    private['source_count']=len(private['source_sha256'])
    private['profile_successor']=dict(actual_staged_runner_preserved=True,root_authorized_once=False,
      actor_RAM_GiB=49,parent_RAM_GiB=1,queue_CPU_count=3,all6_reserved_for_legacy_EX=True,
      only_loaded_GPU=0,added_VRAM_cap_MiB=30000,source_proof='scheduler-job-proof-v1.json required before root admission')
    private['source_proof_passed']=proof_passed
    if proof_passed:private['source_proof']=ref(proof_path)
    private_ref=write('preparation-v1.json',private)
    parent_prep=json.loads((H/(OLD+'parent-preparation-v1.json')).read_text())
    parent_prep['packet'].update(new_refs);parent_prep['source_sha256'].update(source)
    parent_prep['future_root_resource_limits']=copy.deepcopy(env)
    parent_prep['future_root_parent_permit'].update(parent_preparation='EXACT_NEW_PARENT_PREP_REF',
      resource_limits=copy.deepcopy(env),isolated_queue_GPU_indices=list(range(6)))
    parent_prep['source_count']=len(parent_prep['source_sha256'])
    parent_prep['source_proof_passed']=proof_passed
    if proof_passed:parent_prep['source_proof']=ref(proof_path)
    parent_ref=write('parent-preparation-v1.json',parent_prep)
    # The helper still invokes the exact original current-boot model bridge and
    # original model/source gates; only providers and held PREP identities change.
    raw=(H/(OLD+'helper-v1.py')).read_text();changed=raw.replace(OLD,P)
    replacements=(('fdc3c49c359212b8db13b177556b0b798360002976ed69f44f0756e0bd151dcb',assembly['sha256']),
      ('d641fa26f2c1392c35f3b50d7347f1650a06b8d06f274b72871bf74a65168b4d',parent_ref['sha256']),
      ("bytes=81462,sha256='c8079d007c71ccdba320678d535b13577baa93734c6aa6714fcc8c57f9baf9fa'",
       "bytes="+str(private_ref['bytes'])+",sha256='"+private_ref['sha256']+"'"))
    for before,after in replacements:assert changed.count(before)==1;changed=changed.replace(before,after)
    inverse=changed
    for before,after in reversed(replacements):inverse=inverse.replace(after,before)
    assert inverse.replace(P,OLD)==raw
    helper=write('helper-v1.py',changed)
    dispatch=json.loads((H/(OLD+'dispatch-preparation-v1.json')).read_text())
    dispatch.update(private_preparation=private_ref,runtime_parent_preparation=parent_ref,helper=helper,wrapper=controller,
      source_proof_passed=proof_passed,dispatch_ready=False)
    if proof_passed:dispatch['source_proof']=ref(proof_path)
    dispatch['source_sha256'].update(source)
    dispatch['source_sha256'][str(Path(helper['path']).relative_to(ROOT))]=helper['sha256']
    dispatch_ref=write('dispatch-preparation-v1.json',dispatch)
    job=dict(schema='grpo31_native_M2_decode_profile_queue_MANIFEST_PREP_v1',status='HELD_ROOT_REVIEW_PROOF_AND_FRESH_ADMISSION',
      controller=controller,worker=new_refs['worker-v1.py'],assembly=assembly,parent=parent,helper=helper,
      private_preparation=private_ref,parent_preparation=parent_ref,dispatch_preparation=dispatch_ref,
      queue=dict(gpu_indices=list(range(6)),gpu_uuids=uuids,loaded_gpu_indices=[0],
        reserve_reason='Unchanged legacy lab EX lifecycle; GPUs1-5 held idle for isolation; no parallel GPU jobs',
        CPU_count=3,host_RAM_GiB=50,timeout_seconds=240,added_GPU0_VRAM_cap_MiB=30000,
        argv=['/usr/bin/python3',controller['path'],'--execute','--permit','ROOT_FRESH_PERMIT','--permit-sha','ROOT_FRESH_SHA']),
      actor=dict(timeout_seconds=140,ready_deadline_seconds=105,request_wall_seconds=30,timeout_stop_seconds=90,
        max_model_len=32768,KV_bytes=4831838208,max_num_seqs=2,policy='base',seed_indices=[0,1],output_cap=2048),
      root_required_refs=['fresh startup_admission','fresh original-M2 runtime_admission','fresh sealed manifest',
        'fresh source review including all successor files and inverse proof','fresh queue/globalEX/GPU0 owner lease authority',
        'fresh parent permit binding new PREPs and isolated_queue_GPU_indices0-5',
        'retained original M2 operands8939e5...','retained current-boot model bridge and native library/interpreter stat authority'],
      no_AP_minted=True,no_GPU_dispatched=True,no_model_payload_read=True)
    write('manifest-PREP-v1.json',job)
    print(json.dumps(dict(status=job['status'],new_source_files=len(source),queue_seconds=240,RAM_GiB=50)))

if __name__=='__main__':main()
