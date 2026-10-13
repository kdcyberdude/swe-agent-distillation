"""Held B1 replay metadata; preserve original packet and source closure."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PREFIX='baseline32k-large-B1-tail-trim-learner-'
LABEL='baseline32k-large-B1-tail-trim-learner-v1'
F=HERE/'rl32k_baseline_audit_20261012'
OLD=F/'large_learner_memory_diagnostic_PREP_v2/original_admitted.json'
BASE=Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')
CAPS={'0':31400,'1':31400,'2':23500,'3':23500,'4':23500,'5':31400}


def sha(path):
    path=Path(path);before=path.stat();assert before.st_size<=8*2**20,'Only source/compact metadata read here'
    raw=path.read_bytes();after=path.stat()
    assert (before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    return hashlib.sha256(raw).hexdigest()


def build():
    original=json.loads(OLD.read_text());proof_path=HERE/(PREFIX+'CPUproof-v1.json');proof=json.loads(proof_path.read_text())
    assert proof['passed'] and proof['CPU_only'] and proof['check_count']==27
    tail_path=HERE/'baseline32k-native-tail-trim-attention-closed-readout-v2.json'
    assert sha(tail_path)=='28bed277f5328edee065d9415721cc63760bd170248f04f4f0c0aee667aa6d77'
    tail=json.loads(tail_path.read_text());assert tail['numerical_qualified'] and tail['owned_consumer_removed'] and len(tail['cases'])==12
    trim=F/'native_completion_tail_trim_PREP_v1/trim.py';assert sha(trim)=='497f03a8c728db8cc897be70d990a737b83e600412f64511d982ab4fef337cd7'
    paths=[OLD,trim,proof_path,tail_path,F/'native_completion_tail_trim_PREP_v1/CPUproof_v2.json',
        F/'large_learner_memory_diagnostic_PREP_v2/support.py',F/'large_learner_memory_diagnostic_PREP_v2/observer.py',
        HERE/'baseline32k-large-joint-first-prefill-controller-v1.py',
        HERE/'baseline32k-unsloth-large-copy-profile-controller-v14.py',
        HERE/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json',HERE/'baseline32k-new-output-NVMe-resource-v1.json']
    paths.extend(HERE/(PREFIX+x+'-v1.py') for x in ('worker','controller','CPUproof','PREP-build'))
    bridge=HERE/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json'
    additional={str(path):( '933a637899783b714493b57a57da44354ba8d5f36f9497066a0f459e21422886' if path==bridge else sha(path)) for path in paths}
    assert all(additional[path]==value for path,value in proof['source_sha256'].items())
    sources=dict(original['source_sha256']);sources.update(additional)
    # Historical control also pins PM raw images/DSOs. Keep its source identities
    # without opening these binaries or implying a fresh agent hash check.
    original_mounts=list(original['read_only_model_mounts'])
    mounts=original_mounts+[
        dict(host_path=str(F/'large_learner_memory_diagnostic_PREP_v2/support.py'),container_path='/input/original-learner-memory-support-v2.py'),
        dict(host_path=str(trim),container_path='/input/native_completion_tail_trim.py')]
    assert len({x['container_path'] for x in mounts})==len(mounts)
    environment=dict(original['environment'])
    environment.update(TMPDIR='/cache/tmp',XDG_CACHE_HOME='/cache',UNSLOTH_COMPILE_LOCATION='/cache/unsloth',HF_HOME='/cache/hf',
        TRITON_CACHE_DIR='/cache/triton',TORCHINDUCTOR_CACHE_DIR='/cache/inductor',TORCH_HOME='/cache/torch',PYTHONPYCACHEPREFIX='/cache/pycache')
    plan={**original,'schema':'baseline32k_large_B1_tail_trim_learner_PREP_v1','created_UTC':datetime.now(timezone.utc).isoformat(),
        'root_authorized_once':False,'source_review_passed':False,'dispatch_allowed':False,
        'status':'CPU_SOURCE_READY_FRESH_ROOT_COPY_BRIDGE_AND_RESOURCES_HELD','queue_label':LABEL,'kind':'diagnostic',
        'physical_GPU_indices':list(range(6)),'reserved_GPU_UUIDs':original['GPU_UUIDs'],'requested_worker_lease_FD_count':7,
        'worker':dict(path=str(HERE/(PREFIX+'worker-v1.py')),sha256=additional[str(HERE/(PREFIX+'worker-v1.py'))]),
        'controller':dict(path=str(HERE/(PREFIX+'controller-v1.py')),sha256=additional[str(HERE/(PREFIX+'controller-v1.py'))]),
        'source_sha256':sources,'read_only_model_mounts':mounts,'environment':environment,
        'consumer_seconds':600,'parent_seconds':680,'queue_seconds':700,'consumer_ram_gib':48,'max_ram_gib':64,'CPU_threads':4,
        'tail_trim_learner_probe':True,'learner_caps_mib':CAPS,
        'parent_deadline_scope':'680s soft parent;700s hard outer queue;600s consumer+5s kill',
        'readonly_copy_runtime_bridge':dict(path=str(HERE/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json'),sha256='933a637899783b714493b57a57da44354ba8d5f36f9497066a0f459e21422886'),
        'durable_storage_base':str(BASE),'private_cache_path':str(BASE/(LABEL+'-cache')),
        'output_budget_bytes':2*2**30,'private_cache_budget_bytes':4*2**30,'per_file_RLIMIT_bytes':1126*2**20,'disk_floor_including_budgets_bytes':14*2**30,
        'CPUproof':dict(path=str(proof_path),sha256=sha(proof_path),checks=27),
        'root_admission_path':str(HERE/(PREFIX+'admitted-v1.json')),
        'decision':'Does removing only nine inactive trailing PAD0 completion slots allow the unchanged nativeB1 loss and backward over31488+156 represented active tokens to complete with finite nonzero gradients? No actor/optimizer or complete GRPO baseline.',
        'why_cheaper_evidence_insufficient':'Frozen conditional adapter CPU loss/gradient proof and paid12 CUDA attention FW/dQ/dK/dV cases preserve scalar/active prefix semantics on both architectures. They cannot establish full packed-model/recompute/nativehead/gradient-observer lifetimes; the retained untrimmed replay hit its queue VRAM guard before a complete native backward.',
        'sole_math_input_change':'Completion and corresponding per-token values become storage-sharing [:,:156] views; original165 represented packet is retained, no changedactiveIDs/advantage/q fields/num_items_in_batch1221/extra normalization.',
        'unchanged_native_backward':dict(current_gradient_accumulation_steps=8,accelerator_gradient_accumulation_steps=1,external_extra_divide_by8=False,
            optimizer=None,LoRA_rank=32,native_QAT=True,original_checkpointing=True,diagnostic_observer_mode=original['diagnostic_observer_mode']),
        'tail_operation_gate':dict(path=str(tail_path),sha256=sha(tail_path),all12cases=True,actual_SM=['12.0','8.9'],FW_dQ_dK_dV=True,
            scope=tail['numerical_scope'],fullmodel_capacity_qualified=False),
        'inherited_source_identity_scope':'346 historical source/evidence identities and retained copybridge SHA retained without opening raw PM images/DSOs/tensor archives/large stat-map bridge in this CPU agent. Root/actual parent must freshly verify full queued source closure and read-only current copybridge before create/start.',
        'inherited_keeper_fields_scope':'Historical origin receipt/source fields only. This new parent uses copybridge stat+21source verifier and cachedimage; no inspect/lifetime requirement on expired live keepers.',
        'historical_control':dict(path=str(OLD),sha256=sha(OLD),queue_label=original['queue_label'],retained_unmodified=True),
        'diagnostic_acceptance':dict(native_schema='baseline32k_large_B1_tail_trim_learner_actual_v1',native_closed=True,native_loss_finite=True,
            nonzero_actual_gradient=True,trace_closed=True,diagnostic_no_actor=True,diagnostic_no_optimizer=True,actual_optimizer_calls=0,
            no_inherited_2step_or_genuine_update_gate=True,owned_consumer_removed=True),
        'qualification':dict(full_GRPO=False,genuine_optimizer_update=False,q_correspondence=False,training_quality=False,MFU=None,bandwidth=None,speedup=None,
            represented_packet='Reconstructed decoded-text packet; not exact old actor tokenIDs or behavior-policy correspondence'),
        'root_command':['uv','run','--offline','--no-project','--python',str(ROOT/'benchmarks/.venv/bin/python'),str(HERE/(PREFIX+'controller-v1.py')),
            '--run','--output',str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL/'worker')],
        'held_dependencies':['Fresh root AP/currentboot and all7 actual queue lease FDs','Full original input/source identities and exact packet a1843c77... unchanged',
            'Current copied runtime stat+21sources and native metadata/header/weights scope','Actual all6 owners and freshNVMLfree minus originalcaps>=512MiB','14GiBdiskfloor/new outputs','Actual loss and backward/finite nonzero nativegradient completion']}
    return plan


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true')
    if parser.parse_args().build:
        value=build();output=HERE/(PREFIX+'PREP-v1.json');assert not output.exists()
        output.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status=value['status'],source_count=len(value['source_sha256']),sha256=sha(output))))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
