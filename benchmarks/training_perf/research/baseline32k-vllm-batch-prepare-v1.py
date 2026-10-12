"""Create-only private native M2 successor; no authority, service or GPU action."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
OLD = 'grpo31-vllm-megakernel-resume-20261011-scheduler-'
PREFIX = 'baseline32k-vllm-batch-'


def ref(path):
    raw = path.read_bytes()
    assert 0 < len(raw) <= 2**21
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def write(name, value):
    path = HERE / (PREFIX+name)
    raw = (json.dumps(value, indent=2, allow_nan=False)+'\n' if not isinstance(value,str) else value)
    with path.open('x') as stream:
        stream.write(raw)
    return ref(path)


def generate():
    inverse = {}
    def clone(name, replacements=()):
        path = HERE / (OLD+name)
        original = path.read_text()
        changes = [(OLD,PREFIX), *replacements]
        modified = original
        for before,after in changes:
            assert before in modified, (name,before)
            modified = modified.replace(before,after)
        restored = modified
        for before,after in reversed(changes):
            restored = restored.replace(after,before)
        assert restored == original, ('exact_source_inverse',name)
        value = write(name,modified)
        inverse[name] = dict(original=ref(path), successor=value,
            replacements=[dict(before=b,after=a) for b,a in changes], exact_inverse=True)
        return value

    profile = ref(HERE/(PREFIX+'profile-v1.py'))
    runtime = clone('runtime-v1.py', [('3b64c25aa7a2a94a36af4489fadf3e4ff9ebe474a04fe801c8f03eb61e2d3821',profile['sha256'])])
    assembly = clone('assembly-v1.py', [
        ('"(140 if role == \'actor\' else 900)"','"(240 if role == \'actor\' else 900)"'),
        ("manifest['resource_request']['timeout_seconds']=140",
         "manifest['resource_request'].update(timeout_seconds=240,disk_free_min_gib=8,disk_output_quota_gib=1)")])
    parent = clone('parent-v1.py', [
        ("('timeout_seconds=180','timeout_seconds=140')","('timeout_seconds=180','timeout_seconds=240')"),
        ('"req[\'timeout_seconds\'] == 140"','"req[\'timeout_seconds\'] == 240"'),
        ("'230-(time.monotonic()-started)'","'330-(time.monotonic()-started)'"),
        ("'started + 105'","'started + 190'"),
        ("'ready_deadline=started+105'","'ready_deadline=started+190'"),
        ("_tree=ast.parse(_compiled);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())",
         "_disk_seams=((\"req['disk_free_min_gib'] == 50\",\"req['disk_free_min_gib'] == 8\"),(\"req['disk_output_quota_gib'] == 16\",\"req['disk_output_quota_gib'] == 1\"))\nfor _before,_after in _disk_seams:\n    require(_compiled.count(_before)==1,'One explicit reduced disk envelope predicate')\n    _compiled=_compiled.replace(_before,_after)\n_tree=ast.parse(_compiled);_tree.body.pop();exec(compile(_tree,str(_physical),'exec'),globals())"),
        ("changed=body.replace('180','140')","changed=body.replace('180','240')"),
        ("changed.replace('140','180')","changed.replace('240','180')")])
    worker = clone('worker-v1.py', [('61e63f1d142a7d5e97288c3ea2eb5282cfb3d4e176ed754fdac32e0a5e871699',assembly['sha256'])])
    site = clone('site-v1.py', [('61e63f1d142a7d5e97288c3ea2eb5282cfb3d4e176ed754fdac32e0a5e871699',assembly['sha256'])])
    controller = clone('controller-v1.py', [('b75d7f3310ab95f073aeae6048e350eff509635eea6556b9b4c32c9ff6351950',parent['sha256'])])
    sources = {str(Path(v['path']).relative_to(ROOT)):v['sha256'] for v in (profile,runtime,assembly,parent,worker,site,controller,ref(Path(__file__)))}
    refs = dict(zip(('profile-v1.py','runtime-v1.py','assembly-v1.py','parent-v1.py','worker-v1.py','site-v1.py','wrapper-v1.py'),
                    (profile,runtime,assembly,parent,worker,site,controller)))
    refs['job-prepare-v1.py'] = ref(Path(__file__))
    proof = write('source-inverse-v1.json', dict(schema='native_M2_batch_successor_source_inverse_v1',
        exact_inverses=inverse, framework_imports=0, source_proof_passed=False,
        remaining='Run CPUproof-v1.py before root admission; no original arithmetic/sampling/cleanup body change'))
    private = json.loads((HERE/(OLD+'preparation-v1.json')).read_text())
    private['packet'].update(refs)
    private['source_sha256'].update(sources)
    env = private['future_root_resource_envelope']
    env.update(child_wall_seconds=240,parent_wall_seconds=330,queue_wall_seconds=340,artifact_GiB=1)
    private.update(source_count=len(private['source_sha256']),source_proof_passed=False)
    private.pop('source_proof',None)
    private['batch_profile_successor'] = dict(source_inverse=proof, root_authorized_once=False,
        ready_deadline_seconds=190, original_request_wall_seconds=30, original_cleanup_reserve_seconds=90,
        observer_rows_max=64, observer_seconds_max=30, observer_events_max=128,
        original_HTTP_and_sampler_inputs_unchanged=True, disk_floor_GiB=8, disk_output_quota_GiB=1,
        disk_quota_scope='Original lease preflight envelope; no filesystem hard quota or deletion. Root must retain controlled output monitoring.',
        original_closed_actor_artifact_bytes=409318931, predecessor_failed_artifact_bytes=408043637,
        inference_comparison='Actual model forward event spans/gaps by phase,M,graphmode,prefix,scheduledtokens. Wholepair timings with original observers remain diagnostic.',
        no_Mirage_candidate_enabled=True, full32K_M2_capacity_qualified=False)
    private_ref = write('preparation-v1.json',private)
    parent_prep = json.loads((HERE/(OLD+'parent-preparation-v1.json')).read_text())
    parent_prep['packet'].update(refs)
    parent_prep['source_sha256'].update(sources)
    parent_prep.update(source_count=len(parent_prep['source_sha256']),source_proof_passed=False,
        future_root_resource_limits=copy.deepcopy(env),private_assembly_preparation=private_ref)
    parent_prep.pop('source_proof',None)
    parent_prep['future_root_parent_permit'].update(resource_limits=copy.deepcopy(env),isolated_queue_GPU_indices=list(range(6)))
    parent_ref = write('parent-preparation-v1.json',parent_prep)
    helper = clone('helper-v1.py', [
        ('61e63f1d142a7d5e97288c3ea2eb5282cfb3d4e176ed754fdac32e0a5e871699',assembly['sha256']),
        ('00229c931b020365efbcc504186f068e13ae64fa5b4c74c686b0320b0a0391eb',parent_ref['sha256']),
        ("bytes=83725,sha256='961ba6df798f686e74d8aa6e837cbec1d25fd635dbf358a96f658a6262a1f4a6'",
         "bytes="+str(private_ref['bytes'])+",sha256='"+private_ref['sha256']+"'")])
    dispatch = json.loads((HERE/(OLD+'dispatch-preparation-v1.json')).read_text())
    dispatch.update(private_preparation=private_ref,runtime_parent_preparation=parent_ref,helper=helper,
        wrapper=controller,source_proof_passed=False,dispatch_ready=False)
    dispatch.pop('source_proof',None)
    dispatch['source_sha256'].update(sources)
    dispatch['source_sha256'][str(Path(helper['path']).relative_to(ROOT))]=helper['sha256']
    dispatch['source_count']=len(dispatch['source_sha256'])
    dispatch_ref=write('dispatch-preparation-v1.json',dispatch)
    write('manifest-PREP-v1.json', dict(schema='baseline32k_vllm_native_M2_batch_profile_MANIFEST_PREP_v1',
        status='HELD_ROOT_FRESH_REVIEW_AND_AUTHORITY',default_off=True,
        no_AP_issued=True,no_GPU_dispatched=True,controller=controller,helper=helper,
        private_preparation=private_ref,parent_preparation=parent_ref,dispatch_preparation=dispatch_ref,
        source_inverse=proof,source_sha256=dispatch['source_sha256'],
        queue=dict(gpu_indices=list(range(6)),loaded_GPU_indices=[0],CPU_count=3,host_RAM_GiB=50,
            timeout_seconds=340,added_GPU0_VRAM_cap_MiB=30000,other_cards_cap_MiB=512,
            argv=['/usr/bin/python3',controller['path'],'--execute','--permit','ROOT_FRESH_PARENT_PERMIT','--permit-sha','ROOT_FRESH_SHA']),
        actor=dict(timeout_seconds=240,ready_deadline_seconds=190,request_wall_seconds=30,cleanup_seconds=90,
            original_model='gemma-4-31b-it-qat-w4a16-ct',policy='base',TP=1,
            combined_cap=32768,max_num_seqs=2,max_num_batched_tokens=1024,KV_bytes=4831838208,
            original_seed_indices=[0,1],seeds=[2026092900,2026092901],requested_completion_each=2048,
            natural_retained_prompt_tokens_each=2626,forced_outputs_or_padding=False),
        disk=dict(planned_output_GiB=1,floor_GiB=8,hard_filesystem_quota=False),
        root_required=['CPUproof exactsource maps then fresh source review','fresh currentboot/interpreter/native-library stat authority',
            'fresh startup admission','fresh original M2 runtime admission','new sealed actor manifest and source union',
            'fresh queue/globalEX/owners/GPUleases and host RAM/disk','fresh parent permit; no old paid permits reuse'],
        board_energy=None,MFU=None,DRAM_bandwidth=None,PCIe_bandwidth=None,
        numerical_qualified=False,quality_qualified=False,full_GRPO_cycle_qualified=False))
    print(json.dumps(dict(status='HELD_ROOT_FRESH_REVIEW_AND_AUTHORITY',new_source_files=len(sources)+1,
        queue_seconds=340,RAM_GiB=50,GPU_actions=0,framework_imports=0)))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    if args.prepare:
        generate()
    else:
        print('DEFAULT_OFF_NO_AUTHORITY_OR_DISPATCH')
