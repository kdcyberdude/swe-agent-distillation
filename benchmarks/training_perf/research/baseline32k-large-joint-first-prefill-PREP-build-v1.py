"""Build held metadata only; never author root authority or touch model payloads."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PREFIX='baseline32k-large-joint-first-prefill-'
ROOT=HERE.parents[2]
SITE=Path('/alex/gemma-swe-training-perf/rl32k-20261012/runtime103-copy-v1/venv/lib/python3.12/site-packages')
BASE=Path('/alex/gemma-swe-training-perf/01a11951-7ed1-7292-80f5-9aca3ef43197')
LABEL='baseline32k-large-joint-first-prefill-v1'
CAPS={'0':31300,'1':31300,'2':22500,'3':22500,'4':22500,'5':31300}


def sha(path):
    path=Path(path);before=path.stat()
    assert before.st_size<=32*2**20,'Metadata/source-only builder'
    raw=path.read_bytes();after=path.stat()
    assert (before.st_dev,before.st_ino,before.st_size,before.st_mtime_ns,before.st_ctime_ns)==(after.st_dev,after.st_ino,after.st_size,after.st_mtime_ns,after.st_ctime_ns)
    return hashlib.sha256(raw).hexdigest()


def build():
    original_AP=HERE/'baseline32k-large-native-first-prefill-admitted-v2.json'
    native=json.loads(original_AP.read_text())
    proof_path=HERE/(PREFIX+'CPUproof-v1.json');proof=json.loads(proof_path.read_text())
    assert proof['passed'] and proof['CPU_only'] and proof['check_count']==35
    readout=HERE/'baseline32k-D512-prealigned-bool-bias-closed-readout-v1.json'
    operations=json.loads(readout.read_text());assert operations['both_operations_qualified']
    refs=[];qualified=[]
    for item in operations['jobs']:
        assert item['qualified_operation'] and item['controller']['owned_consumer_removed']
        ref=next(x for x in item['evidence'] if x['path'].endswith('/probe/result.json'))
        assert sha(ref['path'])==ref['sha256']
        op=json.loads(Path(ref['path']).read_text());assert op['passed'] and op['closed']
        sm='.'.join(str(x) for x in op['actual_SM']);qualified.append(sm)
        refs.append(dict(host_path=ref['path'],container_path='/input/qualified-bias-SM'+sm+'.json',sha256=ref['sha256']))
    assert set(qualified)=={'12.0','8.9'}
    add_mounts=[
        ('baseline32k-large-joint-first-prefill-binding-v1.py','/input/joint_first_prefill_binding.py'),
        ('baseline32k-large-first-prefill-witness-worker-v1.py','/input/original-first-prefill-worker-v1.py'),
        ('baseline32k-large-banded-prefill-candidate-v1.py','/input/streamed-D256-v1.py'),
        ('baseline32k-large-D512-prealigned-bias-integration-v1.py','/input/owned-D512-binding-v1.py'),
        ('baseline32k-large-prealigned-bias-router-candidate-v1.py','/input/original-large-prealigned-router-candidate-v1.py'),
        ('rl32k_baseline_audit_20261012/gemma512_attention_router_v2.py','/input/original-gemma512-router-v2.py'),
        ('baseline32k-D512-prealigned-bool-bias-candidate-v1.py','/input/prealigned-bias-primitive-v1.py'),
    ]
    mounts=[m for m in native['read_only_model_mounts'] if m['container_path']!='/input/gemma512_attention_router_v2.py']
    mounts.extend(dict(host_path=str(HERE/host),container_path=guest) for host,guest in add_mounts)
    mounts.extend(dict(host_path=x['host_path'],container_path=x['container_path']) for x in refs)
    assert len({m['container_path'] for m in mounts})==len(mounts)
    paths=set(native['source_sha256'])|{str(original_AP),str(readout),str(proof_path)}
    paths.update(str(HERE/(PREFIX+name+'-v1.py')) for name in ('binding','worker','controller','CPUproof','PREP-build'))
    paths.update(m['host_path'] for m in mounts if Path(m['host_path']).is_file() and Path(m['host_path']).stat().st_size<=32*2**20)
    paths.update(str(HERE/name) for name in (
        'baseline32k-large-D512-prealigned-bias-integration-PREP-v1.json',
        'baseline32k-large-D512-prealigned-bias-integration-CPUproof-v1.json',
        'baseline32k-large-banded-prefill-operation-closed-readout-v2.json',
        'baseline32k-large-first-prefill-v2-closed-readout-v1.json',
        'baseline32k-foreign-group8-cost-v6-closed-audit-v3.json',
        'baseline32k-unsloth-large-copy-profile-controller-v14.py',
        'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json',
        'baseline32k-new-output-NVMe-resource-v1.json'))
    paths.update(str(SITE/relative) for relative in (
        'unsloth_zoo/temporary_patches/gemma4_banded_attention.py',
        'unsloth_zoo/temporary_patches/gemma4_flash_sliding.py',
        'transformers/generation/utils.py','transformers/models/gemma4/modeling_gemma4.py'))
    sources={path:sha(path) for path in sorted(paths)}
    assert all(sources[path]==digest for path,digest in native['source_sha256'].items())
    assert all(sources[path]==digest for path,digest in proof['source_sha256'].items())
    environment=dict(native['environment'])
    environment.update(TMPDIR='/cache/tmp',XDG_CACHE_HOME='/cache',UNSLOTH_COMPILE_LOCATION='/cache/unsloth',
        HF_HOME='/cache/hf',TRITON_CACHE_DIR='/cache/triton',TORCHINDUCTOR_CACHE_DIR='/cache/inductor',
        TORCH_HOME='/cache/torch',PYTHONPYCACHEPREFIX='/cache/pycache')
    template=dict(schema='baseline32k_prealigned_bias_router_basis_v1',root_authorized_prefill_screen=False,
        primitive_source_sha256='abce70a95ac5322d5382bc48d9df96d6c1ca7ad23578c8e0b2c2904a2e542a5c',
        router_source_sha256='893b192cba87ced9b9535ae234f07e8ed1b636469572edc4e86f171f5ecfa999',
        integration_max_bias_bytes=8*2**30,numerically_qualified_SM=sorted(qualified),
        passed_closed_primitive_operations=True,owned_operation_cleanup_verified=True,
        primitive_reference_evidence=[dict(path=x['container_path'],sha256=x['sha256']) for x in refs],
        per_device_Torch_allocated_limit_bytes={k:v*2**20 for k,v in CAPS.items()})
    return dict(schema='baseline32k_large_joint_first_prefill_PREP_v1',created_UTC=datetime.now(timezone.utc).isoformat(),
        default_off=True,dispatch_allowed=False,status='CPU_SOURCE_READY_ROOT_AP_BASIS_FRESH_RESOURCES_HELD',
        decision='Can the exact B2/S31488 first full native31B/r32/LongBench G2 generation prefill complete within the original per-device limits after the two already-operation-qualified attention allocation changes?',
        why_cheaper_evidence_insufficient='Native full-model control CUDA-OOMed in its first localD256; fullB2 long D256 operation now passes and removes10.984GiB temporary peak. Separate retained G8/B1 learner nativeD512 OOM and primitive qualification justify the owned global bias representation. Operation proofs cannot establish joint full-model/cache/packed-weight lifetimes.',
        source_sha256=sources,CPUproof=dict(path=str(proof_path),sha256=sha(proof_path),checks=35),
        historical_native_control=dict(path=str(original_AP),sha256=sha(original_AP),not_reused_authority=True),
        queue_label=LABEL,kind='diagnostic',physical_GPU_indices=list(range(6)),GPU_UUIDs=native['GPU_UUIDs'],
        reserved_GPU_UUIDs=native['GPU_UUIDs'],excluded_GPU=6,CPU_threads=4,allowed_CPU_ids=list(range(26)),
        max_ram_gib=64,consumer_ram_gib=48,consumer_seconds=150,parent_seconds=170,queue_seconds=180,
        parent_deadline_scope='170s soft parent;180s hard outer queue;150s consumer+5s kill',
        first_prefill_caps_mib=CAPS,joint_first_prefill_probe=True,measurement_mode='pilot',
        worker=dict(path=str(HERE/(PREFIX+'worker-v1.py')),sha256=sources[str(HERE/(PREFIX+'worker-v1.py'))]),
        controller=dict(path=str(HERE/(PREFIX+'controller-v1.py')),sha256=sources[str(HERE/(PREFIX+'controller-v1.py'))]),
        ROOT_admission_path=str(HERE/(PREFIX+'admitted-v1.json')),
        environment=environment,read_only_model_mounts=mounts,
        root_basis_template_HELD=template,root_basis_new_mount_required='/input/prealigned-bias-router-basis.json',
        root_basis_authoring='ROOT ONLY after fresh admission; add actual new host basis and SHA to both source union and RO mounts. Preserve actual closed refs, and allocated limits as distinct from NVML added-board caps.',
        readonly_copy_runtime_bridge=dict(path=str(HERE/'baseline32k-unsloth103-readonly-copy-runtime-actual-v1.json'),sha256='933a637899783b714493b57a57da44354ba8d5f36f9497066a0f459e21422886'),
        durable_storage_base=str(BASE),private_cache_path=str(BASE/(LABEL+'-cache')),
        output_budget_bytes=2*2**30,private_cache_budget_bytes=4*2**30,per_file_RLIMIT_bytes=1126*2**20,
        storage_free_floor_including_output_cache_bytes=14*2**30,
        external_input_sha256=native['external_input_sha256'],
        original_model_weights_stat_header_gate='Unchanged native metadata2/header/packed410/currentstat gates and original source/input identities; no model payload CPU reading or repeated full-model hash here.',
        unchanged=['represented retained first batch','original actual masks and complete native plain-band verdict','r32 alpha64 LoRA','original QAT packed weights and GEMMs','G2','original1024 completion/cache budget','scale1/dropout0','native model prefill arguments and output','native synchronization and terminal restoration'],
        minimal_change=['only native local caller core pointer after complete native mask predicate','frozen D512 bool->prealignedBF16 representation only ten captured module identities','private original complete _prefill delegation plus stop after full return','diagnostic acceptance and copied-runtime/all6 lease derivative'],
        acceptance_scope=dict(native_entire_model_prefill_returned=True,local_returned_calls=50,global_returned_calls=10,
            attention_bindings_restored=True,prefill_method_restored=True,step=0,reward_groups=0,learner_calls=0,Adam_calls=0,
            generation_returned=False,numerical_quality=False,training_quality=False,MFU=None,bandwidth=None,speedup=None),
        root_command=['uv','run','--offline','--no-project','--python',str(ROOT/'benchmarks/.venv/bin/python'),
            str(HERE/(PREFIX+'controller-v1.py')),'--run','--output',str(ROOT/'benchmarks/results/training_perf/gpu_queue/jobs'/LABEL/'worker')],
        held_dependencies=['Fresh root AP/new bias basis/full source and RO mount identity','Fresh current boot/copybridge/stat+21 implementation source/owners/all7 actual FDs','Fresh NVML free-cap>=512MiB and disk14GiB floor','All six controlled foreign allocation released','Actual runtime complete _prefill binding and50/10 route coverage'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--build',action='store_true')
    if parser.parse_args().build:
        result=build();output=HERE/(PREFIX+'PREP-v1.json');assert not output.exists()
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print(json.dumps(dict(status=result['status'],source_count=len(result['source_sha256']),sha256=sha(output))))
    else:print('{"default_off":true,"framework_GPU_Docker_calls":0}')
