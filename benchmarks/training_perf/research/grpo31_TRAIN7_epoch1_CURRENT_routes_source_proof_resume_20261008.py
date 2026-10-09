"""Cheap exact-reader admission seam proof and audit RAM allocation proposal."""
import copy
import hashlib
import json
import os
import resource
import time
from pathlib import Path
from types import FunctionType

import grpo31_TRAIN7_epoch1_CURRENT_routes_prepare_resume_20261008 as routes
import grpo31_TRAIN7_readout_v4_resume_20261008 as reader

HERE = Path(__file__).resolve().parent
PREFIX = routes.PREFIX


def prove(plan, mode, start=None):
    held_path = HERE / (PREFIX + '-readout-' + mode + '-preparation-v4.json')
    held = routes.read(held_path)
    expected_hashes = plan['source_sha256']

    def pinned(item):
        routes.require(set(item) == {'path', 'sha256'}
            and expected_hashes[item['path']] == item['sha256'], 'Exact represented source/evidence link')
        return {}

    namespace = dict(reader.admission.__globals__, read=lambda path: held,
        sha=lambda path: expected_hashes[str(path)], pinned=pinned)
    gate = FunctionType(reader.admission.__code__, namespace)
    stem, _ = routes.names(mode, start)
    actual = dict(plan, default_off=False, dispatch_admitted=True)
    actual_path = HERE / (stem + '-admitted-plan-v5.json')
    gate(actual, actual_path, mode, 1)
    negatives = []
    for kind in ('missing_audit', 'density_limit_changed', 'extra_source'):
        candidate = copy.deepcopy(actual)
        if kind == 'missing_audit':
            del candidate['observer_audit']
        elif kind == 'density_limit_changed':
            candidate['original_density_limits']['mean_abs'] = .2
        else:
            candidate['source_sha256'][str(HERE / 'unadmitted-extra-source')] = '0' * 64
        try:
            gate(candidate, actual_path, mode, 1)
        except (ValueError, KeyError) as exc:
            negatives.append({'case': kind, 'error': str(exc)})
        else:
            raise ValueError('Original admission must reject: ' + kind)
    return {'mode': mode, 'call_start': start, 'exact_source_count': len(expected_hashes),
        'actual_plan_route': str(actual_path), 'original_admission_positive': True, 'negatives': negatives}


def main():
    began = time.monotonic()
    routes.require(list(os.sched_getaffinity(0)) == [45]
        and os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'Root allocated source-preparation CPU45 only')
    links = routes.frozen_links()
    bindings = routes.root_bindings(links)
    fake_audit = {'path': str(routes.AUDIT), 'sha256': '0' * 64}
    proofs = [prove(routes.make_plan('chunk', bindings, fake_audit, start=start), 'chunk', start)
        for start in range(0, 60, 8)]
    fake_chunks = [{'path': str(HERE / (routes.names('chunk', start)[0] + '-result-v1.json')),
        'sha256': hashlib.sha256(str(start).encode()).hexdigest()} for start in range(0, 60, 8)]
    proofs.append(prove(routes.make_plan('join', bindings, fake_audit, chunks=fake_chunks), 'join'))
    # This negative checks the first gate without reading an actual audit or payload.
    namespace = dict(routes.audit_gate.__globals__, AUDIT=HERE / 'never-created-epoch1-source-proof-audit.json')
    gate = FunctionType(routes.audit_gate.__code__, namespace)
    try:
        gate()
    except ValueError as exc:
        first_gate = str(exc)
    else:
        raise ValueError('Prospective source proof cannot manufacture actual CLOSED0')
    mf_held = HERE / (PREFIX + '-CPU-audit-manifest-preparation-v1.json')
    held = routes.read(mf_held)
    routes.require(held['max_ram_gib'] == .65 and held['timeout_seconds'] == 120
        and held['cpu_threads'] == held['worker_threads'] == 1, 'Exact prospective audit allocation')
    original_audit = HERE / 'grpo31-TRAIN7-independent-epoch0-resume-20261008-readout-audit-result-v2.json'
    control = routes.read(original_audit)
    bounded = HERE.parents[2] / 'grpo_workstation_lab/experiments/GRPO31TRAIN7FASTAPI13786E1OCT08AATTEMPT1/bounded-episode-result.json'
    resource_proposal = dict(schema='grpo31_TRAIN7_epoch1_audit_RAM_binding_proposal_v1',
        default_off=True, dispatch_admitted=False, no_authority_granted=True,
        prospective_CPU_manifest=routes.link(mf_held),
        prospective_CPU_plan=routes.link(HERE / (PREFIX + '-CPU-audit-root-binding-preparation-v1.json')),
        unchanged_reader=routes.link(Path(reader.__file__).resolve()),
        only_resource_change={'field': 'max_ram_gib', 'from': .65, 'to': 2},
        preserve_all_other_manifest_fields_and_original_CPU_plan=True,
        original_reader_AS_and_RSS_ceiling_bytes=2 * 2**30, original_worker_seconds=110,
        original_queue_seconds=120, original_CPU_threads=1, original_math_threads=1,
        audit_loads_full_phase_and_bounded_result_with_cases=True,
        phase_JSON_bytes=21294925, handoff_JSON_bytes=17173422,
        bounded_result_JSON_bytes=bounded.stat().st_size,
        original_control_audit=routes.link(original_audit),
        original_control_peak_RSS_bytes=control['CPU_resources']['peak_RSS_bytes'],
        naive_phase_size_scaled_control_RSS_bytes=round(control['CPU_resources']['peak_RSS_bytes'] * 21294925 / 7491694),
        risk_statement='The old .65GiB reservation is not established for the 60-call epoch. Full phase and separately parsed bounded result coexist. Reuse the existing 2GiB cap; the scaled proxy is a conservative allocation rationale, not a measured epoch1 peak.',
        unchanged_CPU_admission_does_not_compare_CPU_manifest_RAM=True,
        unchanged_archive_gate_binds_original_GPU_manifest=True,
        no_original_reader_GPU_manifest_numeric_or_reward_changes=True,
        source_proof=routes.link(Path(__file__).resolve()))
    proposal = routes.write(HERE / (PREFIX + '-CPU-audit-RAM-binding-proposal-v1.json'), resource_proposal)
    result = dict(schema='grpo31_TRAIN7_epoch1_CURRENT_routes_source_proof_v1', status='PASS',
        represented_original_admission_closure_checks=proofs,
        represented_only_no_actual_payload_source_rehash=True,
        actual_missing_audit_first_gate=first_gate,
        generator=routes.link(Path(routes.__file__).resolve()), guide=routes.link(routes.GUIDE),
        original_reader=routes.link(Path(reader.__file__).resolve()), resource_proposal=proposal,
        original_density_limits={'mean_abs': .02, 'max_abs': .10},
        no_changed_original_evaluator_masks_common_BASE_or_scope=True,
        optimizer_admission=False, K6_admission=False, quality_admission=False,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), math_threads=1,
            wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
            address_space_limit_bytes=resource.getrlimit(resource.RLIMIT_AS)[0],
            GPU_HTTP_Docker_framework_calls=0))
    output = HERE / (PREFIX + '-CURRENT-routes-source-proof-v1.json')
    proof = routes.write(output, result)
    print(json.dumps({'proof': proof, 'resource_proposal': proposal, 'CPU_resources': result['CPU_resources']}))


if __name__ == '__main__':
    main()
