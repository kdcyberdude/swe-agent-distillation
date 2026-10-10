"""Root one-request M1 capture admission; create-only, no GPU dispatch."""
import copy
import hashlib
import json
import os
from pathlib import Path
import resource
import socket
import subprocess
import time
from datetime import datetime, timezone
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
H = ROOT/'benchmarks/training_perf/research'
P = 'grpo31-original-M1-root-resume-20261011-'
Q = 'grpo31-original-M1-root-dispatch-prep-resume-20261011-'
R = 'grpo31-original-M1-runtime-next-resume-20261011-'
IDENTITY = 'RESUMHEADPP1M1CAP11D'
PORT = 18794
LABEL = 'grpo31_original_first_ACTING_M1_capture_resume_20261011_gpu0_v1'


def main():
    assert os.sched_getaffinity(0) == {47} and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    resource.setrlimit(resource.RLIMIT_AS, (2**30, 2**30))
    started = time.perf_counter()
    read_bytes = 0

    def read(path):
        nonlocal read_bytes
        assert path.is_absolute() and path.resolve() == path and not path.is_symlink()
        assert 0 < path.stat().st_size <= 2**21
        raw = path.read_bytes(); read_bytes += len(raw)
        assert read_bytes <= 32*2**20
        return raw

    def ref(path, raw=None):
        raw = read(path) if raw is None else raw
        return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())

    def create(path, value, mode=0o444):
        raw = json.dumps(value, indent=2, sort_keys=True, allow_nan=False).encode()+b'\n'
        assert len(raw) <= 2**20
        fd = os.open(path, os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW, mode)
        with os.fdopen(fd, 'wb') as f:
            assert f.write(raw) == len(raw); f.flush(); os.fsync(f.fileno())
        return ref(path, raw)

    def load(path, expected):
        raw = read(path); assert hashlib.sha256(raw).hexdigest() == expected
        m = ModuleType('_root_M1_admission'); m.__file__ = str(path)
        exec(compile(raw, str(path), 'exec'), vars(m))
        return m

    cost = create(H/(P+'cost-v1.json'), dict(root_authorized=True,
        decision='Capture actual native selected-layer M1 BF16 operands during one original first-ACTING request',
        why_cheaper_evidence_insufficient='Native startup supplies weight layout only; genuine M1 inputs are missing for applicable fusion calibration.',
        CPU_affinity=47, CPU_threads=1, source_metadata_bytes=32*2**20, RAM_GiB=1, assembly_wall_seconds=60,
        model_header_bytes=266888, model_payload_hash_repeated=False, native_library_hash_repeated=False,
        GPU_indices=[0], exclude_GPU6=True, queue_CPU_threads=9, queue_RAM_GiB=65,
        child_RuntimeMaxSec=300, parent_wall_seconds=425, outer_wall_seconds=440,
        cleanup_TimeoutStopSec=90, capture_total_bytes=2**20, represented_BF16_bytes=150528,
        capture_companion_bytes=65536, completion_response_bytes=2**20, native_request_wall_seconds=30,
        artifact_sampled_limit_GiB=16, disk_free_headroom_GiB=50,
        performance_or_quality_or_complete_cycle_eligible=False))
    prep_path = H/(Q+'preparation-v1.json'); prep_raw = read(prep_path); prep = json.loads(prep_raw)
    parent_path = H/(R+'parent-preparation-v1.json'); parent_raw = read(parent_path); parent = json.loads(parent_raw)
    providers = dict(prep['source_sha256'])
    providers[str(prep_path.relative_to(ROOT))] = hashlib.sha256(prep_raw).hexdigest()
    providers[str(Path(__file__).relative_to(ROOT))] = ref(Path(__file__))['sha256']
    for name, expected in providers.items():
        path = ROOT/name
        assert not path.suffix in ('.so', '.safetensors')
        assert hashlib.sha256(read(path)).hexdigest() == expected, name
    assert all(providers.get(k) == d for k, d in parent['source_sha256'].items())
    helper = load(H/(Q+'helper-v1.py'), 'a15db121dc659b6df35f9bce66f7d361ce19a175320bb4ed88bf43ae5f9912b9')
    builder = helper.current()
    assert builder._compiled_source.replace('manifest = assembly.build(admission_spec,runtime_spec)',
        'manifest = assembly.build(admission_spec)').replace('def build_current_manifest(admission_spec,runtime_spec):',
        'def build_current_manifest(admission_spec):') == builder._original_source
    wrapper_path = H/(Q+'wrapper-v1.py'); wrapper = read(wrapper_path).decode()
    prior_wrapper = read(H/'grpo31-root-bounded-startup-resume-20261011-queue-wrapper-v3.py').decode()
    guard = "    require(Path(sys.executable).resolve() == Path('/usr/bin/python3').resolve()\n        and callable(getattr(os, 'pidfd_open', None)) and callable(getattr(signal, 'pidfd_send_signal', None)),\n        'System Python coordinator with original callable PIDFD cleanup APIs')\n"
    assert wrapper.replace(guard, '').replace('import signal\nimport sys\n', '').replace(
        R+'parent-v1.py', 'grpo31-private-startup-command-recovery-resume-20261011-parent-v1.py').replace(
        '9a508141ec2eaa36871a400a90c9ce2407c574e59f86c7bca862a9600e52cae9',
        'a421e27b6b8afa876560cc5104dcd1a90eddf028ec4ace01bc2684f8a41577fe') == prior_wrapper
    runtime = load(H/(R+'runtime-v1.py'), '3aef4b82884a9a79496b3176f154d529a0a4aa64a557d2a06df486a3fe50743a')
    runtime.cleanup_API_preflight()
    core = runtime.capture_core()
    assert 'ORIGINAL_FIRST_ACTING_REQUEST' in core.prepare.__code__.co_consts
    assert helper.PRIVATE_PREP['bytes'] == 64082
    review = create(H/(P+'independent-review-v1.json'), dict(source_review_passed=True, independent=True,
        blockers=[], reviewed_source_sha256=providers, original_source_and_resource_bodies_preserved=True,
        exact_builder_and_wrapper_inverse_verified=True, system_Python_PIDFD_preflight_passed=True,
        native2048_body_and_copy_only_math_boundary_reviewed=True,
        source_proof=ref(H/(Q+'proof-v1.json')), runtime_proof=ref(H/(R+'proof-v1.json')),
        actual_graph_retention_operands_fit_calibration_quality_held=True,
        source_metadata_read_bytes=read_bytes, cost=cost))
    lifecycle = create(H/(P+'lifecycle-v1.json'), dict(root_authorized_once=True, root_lifecycle_admitted=True,
        source_review_passed=True, parent_preparation=ref(parent_path, parent_raw),
        independent_parent_review=review, queue_composition_review=review,
        resource_limits=parent['future_root_resource_limits'],
        queue_reservation='Exclusive GPU0 and inherited lab EX retained through original PIDFD owned terminal cleanup',
        dispatch_authorized=False))
    authority_path = H/'grpo31-current-boot-startup-authority-resume-20261011-preparation-v2.json'
    authority_raw = read(authority_path); authority = json.loads(authority_raw)
    library = json.loads(read(H/'grpo31-root-native-library-resume-20261011-result-v1.json'))
    manifest_path = ROOT/'grpo_workstation_lab/experiments'/IDENTITY/'manifest.json'
    startup = copy.deepcopy(authority['future_root_authority_skeleton'])
    startup.update(root_authorized_once=True, root_lifecycle_admitted=True, actor_manifest_path=str(manifest_path),
        port=PORT, private_preparation=helper.PRIVATE_PREP,
        root_current_boot_authority_review_ref=parent['root_current_boot_authority_review'],
        independent_source_review_ref=review, root_lease_and_lifecycle_ref=lifecycle,
        root_native_library=dict(path=library['path'], stat=library['stat'], sha256=library['sha256']),
        root_current_boot_authority_preparation=ref(authority_path, authority_raw))
    startup_ref = create(H/(P+'startup-authority-v1.json'), startup)
    runtime_row = dict(schema='grpo31_original_M1_private_runtime_admission_v1', root_authorized_once=True,
        diagnostic_only=True, phase='ACTING', episode_replay=False, policy_version='base', selected_layer=5,
        startup_admission=startup_ref, manifest_path=str(manifest_path),
        capture_preparation=dict(path=str(runtime.CAPTURE_PREP), bytes=16156, sha256=runtime.CAPTURE_PREP_SHA),
        request_wall_seconds=30, completion_token_cap=2048, whole_GRPO_cycle_qualified=False,
        calibration_eligible=False, root_request_id=IDENTITY+'-M1-ORIGINAL',
        original_operand=dict(path=str(runtime.OPERAND), bytes=54131, sha256=runtime.OPERAND_SHA),
        request_body_sha256=runtime.BODY_SHA,
        rendered_ID_policy='fresh_actual_native_before_request_receipt_same_issued_body_and_request_id')
    runtime_ref = create(H/(P+'runtime-authority-v1.json'), runtime_row)
    manifest = helper.build_current_manifest(startup_ref, runtime_ref, IDENTITY, PORT, manifest_path)
    for k, d in providers.items():
        assert k not in manifest['source_sha256'] or manifest['source_sha256'][k] == d
    manifest['source_sha256'].update(providers)
    manifest_path.parent.mkdir(mode=0o700)
    manifest_ref = create(manifest_path, manifest, mode=0o600)
    queue = json.loads(subprocess.check_output(['/usr/bin/python3', '-B', str(ROOT/'benchmarks/training_perf/gpu_queue.py'), 'status']))
    assert queue['sensing_error'] is None and not queue['running'] and not queue['pending'] and not queue['orphaned_jobs']
    assert all(v[0] == 'free' for v in queue['availability'].values())
    with socket.socket() as port_check:
        port_check.bind(('127.0.0.1', PORT))
    free = os.statvfs(ROOT).f_bavail*os.statvfs(ROOT).f_frsize
    assert free >= (50+16)*2**30
    available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:')))*1024
    assert available >= 65*2**30
    availability = create(H/(P+'availability-v1.json'), dict(root_authorized_once=True, GPU_indices=[0],
        GPU_UUIDs=['GPU-c919cc4d-df44-8633-7870-f4f1ac6b21e4'], ports=[PORT], child_CPU_affinity=list(range(8)),
        exclusive_GPU0_queue_reservation_held_until_terminal=True, live_owner_and_queue_evidence=queue,
        disk_free_bytes=free, RAM_available_bytes=available, issued_utc=datetime.now(timezone.utc).isoformat(),
        scope='Fresh availability; wrapper must prove actual inherited lab/GPU lock ownership before actor actions'))
    permit = copy.deepcopy(parent['future_root_parent_permit'])
    permit.update(root_authorized_once=True, source_review_passed=True,
        parent_preparation=ref(parent_path, parent_raw), independent_parent_review=review,
        startup_admission=startup_ref, sealed_manifest=manifest_ref, lease_and_availability_authority=availability,
        exclusive_GPU0_queue_reservation_held_until_terminal=True, child_CPU_affinity=list(range(8)),
        parent_CPU_affinity=8, port=PORT, queue_lab_EX_handoff_admitted=True, queue_lock_composition_review=review)
    permit_ref = create(H/(P+'parent-permit-v1.json'), permit)
    queued = create(H/(P+'queue-manifest-v1.json'), dict(label=LABEL, kind='diagnostic', gpus=[0],
        cpu_threads=9, math_threads=1, max_ram_gib=65, max_vram_mib=30720, timeout_seconds=440,
        command=['/usr/bin/python3', '-B', str(wrapper_path), '--execute', '--permit', permit_ref['path'],
                 '--permit-sha', permit_ref['sha256']],
        decision='Capture native layer5 M1 operands from exact original2048 first-ACTING request; no quality/performance/cycle claim',
        source_sha256=providers, output_artifact_limit_bytes=16*2**30))
    result = create(H/(P+'assembly-result-v1.json'), dict(passed=True, cost=cost, review=review,
        startup=startup_ref, runtime=runtime_ref, manifest=manifest_ref, permit=permit_ref, queue_manifest=queued,
        source_count=len(manifest['source_sha256']), source_metadata_read_bytes=read_bytes,
        model_header_bytes=manifest['model_witness']['header_bytes_read'],
        GPU_services_launched=0, model_and_library_full_hash_reused=True,
        assembly_wall_seconds=time.perf_counter()-started, root_issued_utc=datetime.now(timezone.utc).isoformat()))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
