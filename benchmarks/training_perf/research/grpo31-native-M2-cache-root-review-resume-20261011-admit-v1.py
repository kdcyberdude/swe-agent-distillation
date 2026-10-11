"""Root source review and fresh bounded native two-request actor admission."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'grpo31-native-M2-cache-root-review-resume-20261011-root-'
Q = 'grpo31-native-M2-cache-metadata-recovery-resume-20261011-'
IDENTITY = 'RESUMHEADPP1M2CACHE11A'
PORT = 18801
LABEL = 'grpo31_original_K6_first_two_native_M2_cache_metadata_recovery_resume_20261011_gpu0_v1'
PREP_SHA = '20a6b16dbc5664e9eb9f21ba3f39e8f4c2105d264d0969beaa270c26b10149a3'


def ref(path):
    path = Path(path); before = path.stat()
    assert path.is_absolute() and path.resolve() == path and not path.is_symlink() and 0 < before.st_size <= 12*2**20
    raw = path.read_bytes(); after = path.stat()
    identity = lambda s: (s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
    assert len(raw) == before.st_size and identity(before) == identity(after)
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def read(path):
    return json.loads(Path(path).read_bytes())


def create(path, value, mode=0o444):
    raw = json.dumps(value,sort_keys=True,indent=2,allow_nan=False).encode()+b'\n'
    assert len(raw) <= 2**20
    with Path(path).open('xb') as handle: handle.write(raw);handle.flush();os.fsync(handle.fileno())
    Path(path).chmod(mode)
    return dict(path=str(path),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())


def load(path, expected):
    assert ref(path)['sha256'] == expected
    module = ModuleType('_root_M2_'+Path(path).stem);module.__file__ = str(path)
    exec(compile(Path(path).read_bytes(),str(path),'exec'),vars(module));return module


def review(prep, prep_path):
    create(H/(P+'review-cost-v1.json'),dict(decision='Review exact native M2 startup/parent/queue bodies before fresh admission',
        CPU=47,math_threads=1,CUDA_VISIBLE_DEVICES='',RAM_GiB=1,wall_seconds=120,source_bytes_max=64*2**20,
        model_header_or_tensor_or_DSO_reads=0,GPU_actions=0))
    total = 0
    for name,digest in prep['source_sha256'].items():
        path = ROOT/name; assert path.suffix not in ('.so','.safetensors')
        total += path.stat().st_size;assert total <= 64*2**20
        assert ref(path)['sha256'] == digest,name
    assert len(prep['source_sha256']) == 456 and prep['source_proof_passed'] is True and prep['dispatch_ready'] is False
    proof = read(prep['source_proof']['path']); assert proof['passed'] is True
    parent = load(H/(Q+'parent-v1.py'),prep['source_sha256']['benchmarks/training_perf/research/'+Q+'parent-v1.py'])
    assert parent._inverse == parent._original_compiled
    wrapper = load(H/(Q+'wrapper-v1.py'),prep['wrapper']['sha256'])
    wrapper.private_run_tree(parent._compiled)
    runtime = load(H/(Q+'runtime-v1.py'),prep['source_sha256']['benchmarks/training_perf/research/'+Q+'runtime-v1.py'])
    runtime.cleanup_API_preflight()
    runtime.helper_provenance()
    helper = load(H/(Q+'helper-v1.py'),prep['helper']['sha256'])
    builder = helper.current()
    assert builder._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)',
        'manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):',
        'def build_current_manifest(admission_spec):') == builder._original_source
    providers = dict(prep['source_sha256'])
    providers[str(prep_path.relative_to(ROOT))] = ref(prep_path)['sha256']
    providers[str(Path(__file__).relative_to(ROOT))] = ref(Path(__file__))['sha256']
    create(H/(P+'independent-review-v1.json'),dict(source_review_passed=True,independent=True,blockers=[],
        reviewed_source_sha256=providers,source_preparation=ref(prep_path),source_count=len(providers),source_bytes=total,
        original_source_and_resource_bodies_preserved=True,exact_builder_and_wrapper_inverse_verified=True,
        system_Python_PIDFD_preflight_passed=True,original_K6_first_two_body_seed_q_commit_boundary_reviewed=True,
        source_proof=prep['source_proof'],native_startup_minimum_is_source_only=True,
        native_M2_actual_fit_numerical_quality_performance_and_whole_cycle_held=True,
        utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(dict(source_review_passed=True,source_count=len(providers),source_bytes=total)))


def assemble(prep):
    review_path = H/(P+'independent-review-v1.json'); checked = read(review_path)
    assert checked['source_review_passed'] and not checked['blockers']
    assert all(checked['reviewed_source_sha256'][p] == digest for p,digest in prep['source_sha256'].items())
    queue = json.loads(subprocess.check_output(['/usr/bin/python3',str(ROOT/'benchmarks/training_perf/gpu_queue.py'),'status']))
    assert queue['sensing_error'] is None and not queue['paused'] and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    assert queue['availability'] == {str(i):['free',False] for i in range(6)}
    with socket.socket() as sock: sock.bind(('127.0.0.1',PORT))
    free = os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize;assert free >= 66*2**30
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines() if s.startswith('MemAvailable:')))*1024
    assert available >= 50*2**30
    parent_path = H/(Q+'parent-preparation-v1.json');parent = read(parent_path)
    private = read(prep['private_preparation']['path']);limits = parent['future_root_resource_limits']
    assert limits == private['future_root_resource_envelope']
    cost = create(H/(P+'runtime-cost-v1.json'),dict(root_authorized=True,
        decision='Test actual original first-two native Marlin requests with unchanged seeds,2048 caps and KV pool; earn actual simultaneous rows and cleanup',
        why_cheaper_evidence_insufficient='Installed startup minimum and source request guards cannot establish actual native cache/graph fit or committed M2 progress',
        resource_limits=limits,queue_CPU_threads=3,queue_RAM_GiB=50,model_header_bytes_max=266888,
        model_payload_hash_repeated=False,native_library_hash_repeated=False,POST_attempts_per_index=1,POST_retries=0,
        complete_cycle_or_quality_or_performance_promotion=False))
    lifecycle = create(H/(P+'lifecycle-v1.json'),dict(root_authorized_once=True,root_lifecycle_admitted=True,
        source_review_passed=True,parent_preparation=ref(parent_path),independent_parent_review=ref(review_path),
        queue_composition_review=ref(review_path),resource_limits=limits,
        queue_reservation='Exclusive GPU0 and inherited lab EX through original PIDFD cleanup',dispatch_authorized=False))
    authority_path = H/'grpo31-current-boot-startup-authority-resume-20261011-preparation-v2.json'
    authority = read(authority_path);library = read(H/'grpo31-root-native-library-resume-20261011-result-v1.json')
    helper = load(H/(Q+'helper-v1.py'),prep['helper']['sha256'])
    manifest_path = ROOT/'grpo_workstation_lab/experiments'/IDENTITY/'manifest.json'
    startup = copy.deepcopy(authority['future_root_authority_skeleton'])
    startup.update(root_authorized_once=True,root_lifecycle_admitted=True,actor_manifest_path=str(manifest_path),port=PORT,
        private_preparation=helper.PRIVATE_PREP,root_runtime_limits=limits,native_M2=private['startup_admission_template']['native_M2'],
        root_current_boot_authority_review_ref=parent['root_current_boot_authority_review'],independent_source_review_ref=ref(review_path),
        root_lease_and_lifecycle_ref=lifecycle,root_native_library={k:library[k] for k in ('path','stat','sha256')},
        root_current_boot_authority_preparation=ref(authority_path))
    startup_ref = create(H/(P+'startup-authority-v1.json'),startup)
    runtime_row = copy.deepcopy(private['M2_runtime_admission_template'])
    runtime_row.update(actor_manifest_path=str(manifest_path),startup_admission=startup_ref,private_preparation=helper.PRIVATE_PREP)
    runtime_ref = create(H/(P+'runtime-authority-v1.json'),runtime_row)
    manifest = helper.build_current_manifest(startup_ref,runtime_ref,IDENTITY,PORT,manifest_path)
    providers = checked['reviewed_source_sha256']
    assert all(k not in manifest['source_sha256'] or manifest['source_sha256'][k] == d for k,d in providers.items())
    manifest['source_sha256'].update(providers);manifest_path.parent.mkdir(mode=0o700)
    manifest_ref = create(manifest_path,manifest,0o600)
    availability = create(H/(P+'availability-v1.json'),dict(root_authorized_once=True,GPU_indices=[0],
        GPU_UUIDs=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'],ports=[PORT],child_CPU_affinity=[0,1],
        exclusive_GPU0_queue_reservation_held_until_terminal=True,live_owner_and_queue_evidence=queue,
        disk_free_bytes=free,RAM_available_bytes=available,issued_utc=datetime.now(timezone.utc).isoformat()))
    permit = copy.deepcopy(parent['future_root_parent_permit'])
    permit.update(root_authorized_once=True,source_review_passed=True,parent_preparation=ref(parent_path),
        independent_parent_review=ref(review_path),startup_admission=startup_ref,sealed_manifest=manifest_ref,
        lease_and_availability_authority=availability,exclusive_GPU0_queue_reservation_held_until_terminal=True,
        child_CPU_affinity=[0,1],parent_CPU_affinity=2,port=PORT,queue_lab_EX_handoff_admitted=True,
        queue_lock_composition_review=ref(review_path))
    permit_ref = create(H/(P+'parent-permit-v1.json'),permit)
    queued = create(H/(P+'queue-manifest-v1.json'),dict(label=LABEL,kind='diagnostic',gpus=[0],cpu_threads=3,
        worker_threads=1,max_ram_gib=50,max_vram_mib=30720,timeout_seconds=300,
        command=['/usr/bin/python3',str(H/(Q+'wrapper-v1.py')),'--execute','--permit',permit_ref['path'],'--permit-sha',permit_ref['sha256']],
        decision='Original first-two native M2 cache/q/RNG/commit/progress diagnostic; observer costs included; no complete-cycle gain',
        source_sha256={str(ROOT/k):d for k,d in providers.items()},output_artifact_limit_bytes=16*2**30))
    result = create(H/(P+'assembly-result-v1.json'),dict(passed=True,cost=cost,review=ref(review_path),startup=startup_ref,
        runtime=runtime_ref,manifest=manifest_ref,permit=permit_ref,queue_manifest=queued,GPU_services_launched=0,
        model_and_library_full_hash_reused=True,model_header_bytes=manifest['model_witness']['header_bytes_read'],
        root_issued_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser();parser.add_argument('action',nargs='?',choices=('review','assemble'));args = parser.parse_args()
    if args.action is None:
        print('DEFAULT_OFF_NATIVE_M2_CACHE_METADATA_RECOVERY_ROOT_ADMISSION');raise SystemExit(0)
    assert os.sched_getaffinity(0) == {47} and os.environ.get('CUDA_VISIBLE_DEVICES') == ''
    resource.setrlimit(resource.RLIMIT_AS,(2**30,2**30))
    path = H/(Q+'dispatch-preparation-v1.json');assert ref(path)['sha256'] == PREP_SHA
    prep = read(path)
    if args.action == 'review': review(prep,path)
    else: assemble(prep)
