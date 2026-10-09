"""Bounded source/closed-metadata prep; no retained numerical row scan."""
import ast
import hashlib
import json
import os
from pathlib import Path
import resource
import time

import grpo31_ACTING_observer_profile_CPU_journal_screen_resume_20261009 as reader
import grpo31_ACTING_observer_profile_CPU_stage_prepare_resume_20261009 as shared


def main():
    if os.sched_getaffinity(0) != {45}: raise ValueError('Bounded CPU45 source/metadata only')
    began = time.monotonic(); require, sha, read = reader.require, reader.sha, reader.read
    queue = reader.ROOT/'benchmarks/results/training_perf/gpu_queue/jobs/grpo31_ACTING_observer_profile_CPU_original_control_resume_20261009_v2'
    paths = {key: queue/name for key, name in [('job', 'job.json'), ('launch', 'launch.json'), ('receipt', 'receipt.json')]}
    paths['result'] = reader.HERE/'grpo31-ACTING-observer-profile-CPU-original_control-result-v2.json'
    paths['plan'] = reader.HERE/'grpo31-ACTING-observer-profile-CPU-original_control-admitted-plan-v2.json'
    evidence = {key: {'path': str(path), 'sha256': sha(path)} for key, path in paths.items()}
    result, actual = reader.qualified.closed_cpu(evidence)
    require(result['mode'] == 'original_control', 'Genuine qualified original control fixture')
    artifact = Path(actual['artifact']); native = result['ACTING']['native_request_id']
    digest = hashlib.sha256(native.encode()).hexdigest()[:24]
    seals = result['late_sealed_source_sha256']; fixture = []
    for position in range(32):
        action = []
        for kind in reader.journal.KINDS:
            candidates = [name for name in seals if Path(name).parent == artifact/'capture'
                and Path(name).name.startswith(kind+'-') and Path(name).name.endswith('-'+digest+'-'+str(position)+'.json')]
            require(len(candidates) == 1, 'One exact first32 retained original action record')
            name = candidates[0]; action.append(dict(kind=kind, path=name, sha256=seals[name]))
        fixture.append(action)
    code = [Path(__file__).resolve(), Path(reader.__file__).resolve(), Path(reader.journal.__file__).resolve(),
        Path(reader.qualified.__file__).resolve(), Path(reader.original.__file__).resolve(),
        reader.ROOT/'grpo_workstation_lab/adapters/native_current_head_capture_v1.py',
        reader.ROOT/'grpo_workstation_lab/adapters/vllm30_capture_tap_v1.py',
        reader.ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_tap_v2.py',
        reader.ROOT/'grpo_workstation_lab/adapters/vllm30_v2_capture_staged_v5/vllm/v1/worker/gpu/model_runner.py']
    sources = {**actual['source_sha256'], **{str(path): sha(path) for path in [*paths.values(), *code]}}
    sources.update({row['path']: row['sha256'] for action in fixture for row in action})
    for path in code: compile(ast.parse(path.read_text()), str(path), 'exec')
    binding = dict(source_contract='Retained original ACTING three-record complete-action durability candidate v1',
        original_strict_control_result_sha256=evidence['result']['sha256'],
        original_worker_module_sha256=sha(code[-1]),
        original_NATIVE_CURRENT_source_sha256=sha(code[-4]),
        framing_source_sha256=sha(reader.journal.__file__))
    synthetic = [dict(kind=kind, name=kind+'-source-only.json', payload=(kind+'\n').encode()) for kind in reader.journal.KINDS]
    packet, frame_sha = reader.journal.frame(0, reader.journal.ZERO, binding, synthetic)
    recovered, tail = reader.journal.recover(packet, binding)
    require(tail is None and recovered[0]['records'] == synthetic, 'Synthetic exact three-record serialization proof')
    for cut in range(len(packet)):
        complete, failure = reader.journal.recover(packet[:cut], binding)
        require(not complete and (failure is None) == (cut == 0), 'No partially serialized frame earns an action')
    duplicate, failure = reader.journal.recover(packet+packet, binding)
    require(len(duplicate) == 1 and failure is not None, 'Duplicate sequence cannot earn a second action')
    proof_path = reader.HERE/(reader.PREFIX+'source-proof-v1.json')
    shared.append(proof_path, dict(schema='ACTING_action_journal_source_only_preparation_proof_v1',
        frame_length=len(packet), frame_sha256=frame_sha, exact_three_record_roundtrip=True,
        every_synthetic_byte_truncation_rejected=True, duplicate_sequence_retained_as_failure=True,
        raw_actual_record_reads_or_hashes=0, actual_GPU_HTTP_framework_service_calls=0,
        changed_contract='One durable complete-action frame instead of three individually durable intermediate returns. Original files/first failures remain controls.',
        source_dependency='Raw CURRENT file SHA is computed from staged original bytes before committed CURRENT record; append+fsync all three exact bytes before native postprocess returns.',
        source_before_output_return='Pinned synchronous model_runner calls capture_postprocess after native bookkeeping and before returning async_output; original observer rejects async scheduling/speculation.',
        unearned_native_checks=['Actual fresh worker hook/import provenance and exact source equality',
            'Successful per-action fsync before worker output return/IPC',
            'Engine-process terminal/HTTP exact token and selected-score joins',
            'All60 immutable BASE resident and original selected CURRENT parity .02mean/.10max',
            'Finite caps/exact cleanup and fresh matched original fixed ACTING request',
            'Whole-cycle and training-quality qualification after any proposed rollout optimization'],
        CPU=dict(affinity=[45], seconds=time.monotonic()-began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)))
    sources[str(proof_path)] = sha(proof_path)
    plan = dict(schema='ACTING_original_retained_record_action_journal_CPU_screen_ready_v1',
        default_off=True, dispatch_admitted=False, source_sha256=sources,
        CPU_job_label='grpo31_ACTING_observer_profile_CPU_journal_screen_resume_20261009_v1',
        command=['/usr/bin/python3', str(Path(reader.__file__).resolve()), '--run', '--plan', str(reader.ACTUAL), '--output', str(reader.OUTPUT)],
        decision='Earn exact retained-record/token/CURRENT joins and typed crash prefixes; screen three fsync barriers versus one authoritative complete-action barrier before a fresh native fixed-call candidate.',
        strict_control_CPU=evidence, fixture=fixture, source_binding=binding,
        private_scratch=str(reader.HERE/(reader.PREFIX+'retained-operation-attempt1-v1')),
        resource_bounds=dict(CPU=1, math_threads=1, RAM_GiB=2, worker_seconds=110, queue_seconds=120,
            retained_fixture_actions=32, files_per_action=3, scratch_bytes=16*2**20, journal_fixture_bytes=8*2**20),
        selected_CURRENT_thresholds={'mean_abs': .02, 'max_abs': .10},
        no_original_model_sampling_seeds_limits_q_objective_or_quality_change=True,
        mathematical_and_owning_source_contracts_preserved=True,
        intermediate_durability_contract_change_explicit=True,
        GPU_dispatch_or_full_policy_optimizer_K6_hardware_limit_authority=False)
    shared.append(reader.PREP, plan)
    mf = reader.HERE/(reader.PREFIX+'ready-manifest-v1.json'); shared.append(mf, shared.manifest(plan, reader.PREP))
    print(json.dumps(dict(ready_preparation_sha256=sha(reader.PREP), ready_manifest_sha256=sha(mf),
        source_proof_sha256=sha(proof_path), held_sources=len(sources), actual_AP_sources=len(sources)+2,
        actual_MF_sources=len(sources)+3, actual_retained_row_reads_or_hashes=0)))


if __name__ == '__main__': main()
