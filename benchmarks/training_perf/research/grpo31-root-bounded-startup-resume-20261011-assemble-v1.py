"""Root-only create-once startup assembly; launches no service or GPU."""
import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

ROOT = Path('/home/kd/Desktop/proj/gemma_swe')
HERE = ROOT / 'benchmarks/training_perf/research'
PREFIX = 'grpo31-root-bounded-startup-resume-20261011-'
PARENT = HERE / 'grpo31-private-startup-parent-resume-20261011-preparation-v1.json'
REVIEW = HERE / 'grpo31-private-startup-parent-independent-resume-20261011-review-v1.json'
AUTHORITY = HERE / 'grpo31-current-boot-startup-authority-resume-20261011-preparation-v2.json'
LIBRARY = HERE / 'grpo31-root-native-library-resume-20261011-result-v1.json'
HELPER = HERE / 'grpo31-current-boot-startup-authority-resume-20261011-helper-v2.py'


def ref(path):
    raw = path.read_bytes()
    return dict(path=str(path), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())


def create(path, value):
    with path.open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
    path.chmod(0o444)
    return ref(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--assemble', action='store_true')
    parser.add_argument('--identity')
    parser.add_argument('--port', type=int)
    parser.add_argument('--lifecycle-review', type=Path)
    args = parser.parse_args()
    if not args.assemble:
        print(json.dumps(dict(status='DEFAULT_OFF_ROOT_STARTUP_ASSEMBLY', GPU_calls=0)))
        return
    assert args.identity and args.port and args.lifecycle_review.is_absolute()
    prep, review, authority, library, lifecycle = [json.loads(p.read_bytes()) for p in
        (PARENT, REVIEW, AUTHORITY, LIBRARY, args.lifecycle_review)]
    assert review['source_review_passed'] and lifecycle['source_review_passed']
    assert review['reviewed_source_sha256'] == prep['source_sha256']
    source_bytes = 0
    for name, digest in prep['source_sha256'].items():
        p = ROOT / name
        assert 0 < p.stat().st_size <= 2**21
        raw = p.read_bytes(); source_bytes += len(raw)
        assert source_bytes <= 32 * 2**20 and hashlib.sha256(raw).hexdigest() == digest
    cost = create(HERE / (PREFIX + 'assembly-cost-v1.json'), dict(
        utc=datetime.now(timezone.utc).isoformat(), decision='Original current startup manifest and bounded owned lifecycle; no actor dispatch',
        CPU_threads=1, CPU_affinity=46, math_threads=1, CUDA_visible_devices='', RAM_GiB=1, wall_seconds=60,
        source_metadata_max_bytes=32 * 2**20, source_single_max_bytes=2**21,
        original_checkpoint_header_max_bytes=8 * 2**20 + 8, expected_header_bytes=266888,
        model_payload_bytes=0, native_library_payload_bytes=0, existing_current_boot_full_hash_reused=True,
        parent_review=ref(REVIEW), lifecycle_review=ref(args.lifecycle_review)))
    lifecycle_authority = create(HERE / (PREFIX + 'lifecycle-admission-v1.json'), dict(
        root_authorized_once=True, root_lifecycle_admitted=True, source_review_passed=True,
        parent_preparation=ref(PARENT), independent_parent_review=ref(REVIEW),
        queue_composition_review=ref(args.lifecycle_review), resource_limits=prep['future_root_resource_limits'],
        queue_reservation='GPU0 UUID EX through terminal cleanup; original lab EX admission/cleanup preserved',
        dispatch_authorized=False, GPU_available_now=False,
        dispatch_dependency='Full-six SFT must finish and release leases; root then checks fresh availability and issues exact parent permit')))
    path = ROOT / 'grpo_workstation_lab/experiments' / args.identity / 'manifest.json'
    spec = authority['future_root_authority_skeleton']
    spec.update(root_authorized_once=True, root_lifecycle_admitted=True, actor_manifest_path=str(path), port=args.port,
        root_current_boot_authority_review_ref=prep['root_current_boot_authority_review'],
        independent_source_review_ref=prep['independent_private_assembly_review'],
        root_lease_and_lifecycle_ref=lifecycle_authority,
        root_native_library=dict(path=library['path'], stat=library['stat'], sha256=library['sha256']),
        root_current_boot_authority_preparation=ref(AUTHORITY))
    spec_ref = create(HERE / (PREFIX + 'startup-admission-v1.json'), spec)
    helper = ModuleType('_root_startup_assembly'); helper.__file__ = str(HELPER)
    assert ref(HELPER)['sha256'] == '5adaf9cb2ea648cbd522aa3adda847f95f354acd5527775d4fc97c9139eb6573'
    exec(compile(HELPER.read_bytes(), str(HELPER), 'exec'), helper.__dict__)
    manifest = helper.build_current_manifest(spec_ref)
    manifest = helper.current_source_union(manifest, prep['source_sha256'])
    manifest['source_sha256'][str(PARENT.relative_to(ROOT))] = ref(PARENT)['sha256']
    path.parent.mkdir(mode=0o700)
    manifest_ref = create(path, manifest)
    result = create(HERE / (PREFIX + 'assembly-result-v1.json'), dict(
        schema='grpo31_root_current_startup_manifest_assembly_v1', passed=True, cost=cost,
        startup_admission=spec_ref, sealed_manifest=manifest_ref, actual_source_map_count=len(manifest['source_sha256']),
        parent_source_map_checked_bytes=source_bytes, checkpoint_header_bytes=manifest['model_witness']['header_bytes_read'],
        model_payload_bytes=0, native_library_payload_bytes=0, GPU_calls=0, services_launched=0,
        dispatch_authorized=False, numerical_qualified=False, pilot_quality_qualified=False,
        broader_quality_qualified=False, complete_GRPO_cycle_qualified=False))
    print(json.dumps(result))


if __name__ == '__main__':
    main()
