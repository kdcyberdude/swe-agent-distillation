"""Explicit completed-job scalar/source closure. No arrays, references or traces opened."""
import argparse
import hashlib
import json
import math
import os
import resource
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

R = Path(__file__).resolve().parents[3]
H = R / 'benchmarks/training_perf/research'
O = R / 'benchmarks/results/training_perf/gpu_queue/jobs'
P = 'sft31-current-attention-fused-pack-training-resume-20261010-'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    if not parser.parse_args().run:
        raise SystemExit('Default off: use --run for the four completed named jobs only.')
    started = time.monotonic()
    cache, pins, checks = {}, {}, {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks[name] = True

    def read(path):
        path = Path(path).resolve()
        key = str(path)
        if key not in cache:
            check('owned_root_and_no_payload_or_trace', path.is_relative_to(R) and path.suffix not in
                  ('.safetensors', '.pt', '.pth', '.bin', '.npz', '.npy', '.cubin', '.ptx') and
                  'trace.json' not in path.name)
            check('per_file_16MiB', path.stat().st_size <= 16 * 2**20)
            raw = path.read_bytes()
            cache[key] = raw
            check('logical_read_64MiB', sum(map(len, cache.values())) <= 64 * 2**20)
            pins[key] = dict(path=key, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
        return cache[key]

    def pin(path):
        read(path)
        return pins[str(Path(path).resolve())]

    def data(path):
        return json.loads(read(path))

    def join(ref):
        actual = pin(ref['path'])
        check('pin_' + ref['sha256'], all(actual[k] == ref[k] for k in ('path', 'bytes', 'sha256')))
        return actual

    def finite(value):
        if isinstance(value, float):
            return math.isfinite(value)
        if isinstance(value, list):
            return all(finite(v) for v in value)
        if isinstance(value, dict):
            return all(finite(v) for v in value.values())
        return True

    def stat_tree(path):
        sizes = [p.stat().st_size for p in path.rglob('*') if p.is_file()]
        return dict(files=len(sizes), bytes=sum(sizes), max_file_bytes=max(sizes, default=0),
                    scope='Stat only; no cache, PTX, binary or trace contents opened.')

    check('CPU44_empty_CVD_math1_AS4GiB', os.sched_getaffinity(0) == {44} and
          os.environ.get('CUDA_VISIBLE_DEVICES') == '' and resource.getrlimit(resource.RLIMIT_AS)[0] == 4 * 2**30 and
          all(os.environ.get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))
    admission_path = H / (P + 'root-operation-actual-admission-v1.json')
    review_path = H / (P + 'root-operation-source-review-v1.json')
    admission, review = data(admission_path), data(review_path)
    join(admission['source_review'])
    check('root_admission_and_four_arms', review['source_review_passed'] and len(admission['prepared']) == 4 and
          admission['framework_imports'] == admission['GPU_calls'] == admission['tensor_reference_payload_reads'] == 0)
    for ref in review['reviewed_sources'].values():
        join(ref)
    proof_path = H / (P + 'operation-source-proof-v1.json')
    proof = data(proof_path)
    check('focused_source_proof_reused_not_replayed', proof['passed'] and all(proof['checks'].values()))
    jobs, source_joins, screens = {}, [], []
    for arm in admission['prepared']:
        scope, card = arm['scope'], arm['GPU']
        key = scope + '_gpu' + str(card)
        label = f'sft31_current_attention_generic_fused_pack_{scope}_resume_20261010_gpu{card}_v1'
        d = O / label
        check(key + '_actual_admission', arm['actual_CPU_admission_passed'] and arm['queue_validation_passed'])
        ap_pin, mf_pin = join(arm['AP']), join(arm['MF'])
        ap, mf = data(ap_pin['path']), data(mf_pin['path'])
        job, launch, receipt = data(d / 'job.json'), data(d / 'launch.json'), data(d / 'receipt.json')
        report_path = d / 'worker/centered-BF16-fused-pack-training-screen.json'
        report = data(report_path)
        check(key + '_C0_and_exact_namespace', ap['job_label'] == mf['label'] == receipt['label'] == label and
              receipt['exit_code'] == 0 and receipt['reason'] == 'completed' and not receipt['timed_out'])
        check(key + '_MF_job_launch_exact', job == mf and pin(d / 'job.json')['sha256'] == mf_pin['sha256'] ==
              launch['job_sha256'] and launch['source_sha256'] == mf['source_sha256'])
        check(key + '_command_workspace_threads_UUID_leases', receipt['command'] == launch['command'] ==
              [ap['root_command']['python'], *ap['root_command']['argv']] and
              launch['command'][:5] == mf['command'][:5] and launch['environment']['CUBLAS_WORKSPACE_CONFIG'] ==
              ap['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8' and 'TRITON_CACHE_DIR' not in mf['environment'] and
              launch['gpus'] == receipt['gpus'] == mf['gpus'] == [card] and launch['uuids'] == [ap['GPU']['UUID']] and
              launch['environment']['CUDA_VISIBLE_DEVICES'] == ap['GPU']['UUID'] and
              all(launch['environment'].get(k) == '1' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS')) and
              len(report['lease_FDs']) >= 2 and all(type(v) is int and v >= 0 for v in report['lease_FDs']))
        join(ap['root_source_admission'])
        check(key + '_actual_review_binding', ap['root_source_admission']['path'] == str(review_path) and
              not ap['default_off'] and ap['dispatch_allowed'])
        prep = data(H / (P + f'operation-{scope}-prepare-runner-gpu{card}-v1.json'))
        check(key + '_protected_preparation', set(ap) == set(prep) | {'root_source_admission'} and
              all(ap[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')))
        for path, digest in ap['source_sha256'].items():
            check(key + '_AP_source_' + digest, pin(path)['sha256'] == digest)
        for path, digest in mf['source_sha256'].items():
            current, archive = pin(path), pin(d / 'sources' / digest)
            check(key + '_current_archive_' + digest, current['sha256'] == archive['sha256'] == digest and
                  current['bytes'] == archive['bytes'])
            source_joins.append(dict(job=label, current=current, archive=archive))
        metadata_pin = join(ap['metadata'][scope])
        metadata = data(metadata_pin['path'])
        original_ap_pin, producer_pin = join(ap['original_reference_AP']), join(ap['retained_reference_producer'])
        original_ap, producer = data(original_ap_pin['path']), data(producer_pin['path'])
        reference = ap['retained_references'][scope]
        reference_case = next(c for c in producer['cases'] if c['kind'] == scope)
        join(ap['capture_provenance'])
        check(key + '_represented_input_reference_metadata_identity', original_ap['capture_join']['metadata'][scope] == ap['metadata'][scope] and
              original_ap['capture_join']['root_capture_review'] == ap['capture_provenance'] and
              all(reference_case['reference'][k] == reference[k] for k in ('path', 'bytes', 'sha256')) and
              ap['independent_reference_math_input_reusable'] and ap['numerical_policy_unchanged'] and
              ap['precision_variants'] == ['BF16'] and ap['legacy_1e6_pair_diagnostic_only'] is None)
        dim, kv, group, window = (256, 16, 2, 1024) if scope == 'local' else (512, 4, 8, None)
        expected_shapes = dict(Q=[1, 32, 1924, dim], K=[1, kv, 1924, dim], V=[1, kv, 1924, dim], gO=[1, 1924, 32, dim])
        check(key + '_retained_geometry_math_and_incoming', metadata['completed'] and metadata['kind'] == scope and
              metadata['query_chunk'] == 1024 and metadata['groups'] == group and metadata['window'] == window and
              metadata['scaling'] == 1 and metadata['dropout'] == 0 and metadata['module_is_causal'] and
              metadata['mask_type'] == 'TrainingMask' and metadata['mask_length'] == 1924 and
              metadata['mask_window'] == window and all(metadata['tensors'][n]['shape'] == shape and
              metadata['tensors'][n]['dtype'] == 'torch.bfloat16' and len(metadata['tensors'][n]['represented_sha256']) == 64
              for n, shape in expected_shapes.items()))
        check(key + '_two_complete_operations_and_no_reference_rerun', report['full_operations_completed'] == ap['full_operations'] == 2 and
              report['references_computed'] == report['FP64_contractions'] == ap['new_reference_runs'] ==
              ap['native_control_reruns'] == ap['additional_profile_replays'] == 0)
        check(key + '_cleanup_and_original_qualification_holds', report['flags_restored'] and report['owned_allocator_cleanup_pass'] and
              report['final_allocator_bytes'] == 0 and report['secondary_cleanup_errors'] == [] and
              all(v is False for v in report['qualification'].values()))
        check(key + '_declared_resource_fit', receipt['wall_seconds'] <= 75 and report['whole_worker_seconds'] <= 60 and
              mf['timeout_seconds'] == 75 and mf['max_ram_gib'] == 4 and mf['cpu_threads'] == mf['worker_threads'] == 1 and
              len(launch['cores']) == 1 and report['peak_allocator_bytes'] <= 3 * 2**30 and
              mf['max_gpu_memory_mib'] == {str(card): 4096})
        prelude = report['pointwise_eager_parity_prelude']
        check(key + '_same_kernel_actual_182_bit_parity', prelude['passed'] and prelude['finite'] and
              prelude['high_BF16_bits_equal'] and prelude['low_BF16_bits_equal'] and prelude['flags_restored'] and
              prelude['secondary_flag_errors'] == [] and prelude['elements'] == 182 and
              prelude['full_operation_credit'] == prelude['reference_calls'] == prelude['FP64_contractions'] == 0)
        check(key + '_one_case_one_variant', len(report['cases']) == 1 and report['cases'][0]['kind'] == scope and
              len(report['cases'][0]['variants']) == 1)
        variant = report['cases'][0]['variants'][0]
        strict, jit = variant['strict_scope'], variant['actual_Triton_JIT_ledger']
        check(key + '_all_actual_ledgers', variant['actual_manual_dtype_ledger'] == ap['expected_actual_runtime_ledger_two_operations'] and
              variant['actual_pack_ledger'] == ap['expected_actual_pack_ledger_two_operations'] and
              variant['actual_fused_pack_ledger'] == ap['expected_actual_fused_ledger_two_operations'] and
              all(strict.get(k) == v for k, v in ap['actual_manual_runtime_guard_required'].items()) and
              all(strict[k] == variant[k] for k in ('actual_pack_ledger', 'actual_fused_pack_ledger', 'actual_Triton_JIT_ledger')))
        incoming = report['empty_fill_initial']
        expected_fill = dict(entries=4, completed=4, restored=4, incoming=[incoming] * 4, secondary_errors=[])
        check(key + '_owned_fill_all_four_entries_restored', type(incoming) is bool and report['empty_fill_restored'] and
              report['empty_fill_final'] == incoming and strict['empty_fill_initial'] == strict['empty_fill_final'] == incoming and
              strict['actual_empty_fill_ledger'] == variant['actual_empty_fill_ledger'] == expected_fill)
        target = ap['GPU']['capability'][0] * 10 + ap['GPU']['capability'][1]
        check(key + '_kernel_compiler_identity_actual_counts', jit['compiled_specializations'] == len(jit['compiled']) == 3 and
              jit['Triton_version'] == '3.7.1' and jit['calls'] == {'micro': 1, 'operation': 64 if scope == 'local' else 16} and
              jit['cache_environment_unchanged'] and jit['cache_directory'] == str(d / 'worker/triton-cache') and
              sum(c['stage_first_seen'] == 'micro' for c in jit['compiled'].values()) == 1 and
              jit['actual_PTX_check'] == 'separate RN sub/mul, BF16 RTNE, no FMA' and
              all(c['target_arch'] == target and c['num_warps'] == 4 and c['enable_fp_fusion'] is False and
                  c['enable_reflect_ftz'] is False and len(c['PTX_sha256']) == 64 and c['PTX_bytes'] <= 2**20 and
                  c['first_call_host_seconds_including_compile_launch'] >= 0 for c in jit['compiled'].values()))
        cache_stat, artifacts = stat_tree(d / 'worker/triton-cache'), stat_tree(d / 'worker')
        check(key + '_cache_and_artifact_stat_caps', cache_stat['bytes'] == jit['cache']['bytes'] and
              cache_stat['files'] == jit['cache']['files'] and artifacts['bytes'] <= 64 * 2**20 and artifacts['max_file_bytes'] <= 16 * 2**20)
        metrics = {}
        for name, metric in variant['metrics'].items():
            precision, repeat = metric['predeclared_BF16_precision_screen'], metric['repeat']
            row = precision['row_diagnostics']
            check(key + '_' + name + '_unchanged_precision_screen', precision['passed'] and precision['finite'] and finite(precision) and
                  precision['coordinate_failures'] == precision['row_failures'] == precision['exact_zero_row_failures'] == 0 and
                  precision['first32_significant_coordinate_outliers'] == [])
            check(key + '_' + name + '_exact_repeat', repeat['passed'] and repeat['finite'] and repeat['relative_L2'] == repeat['max_abs'] == 0 and
                  repeat['coordinate_failures'] == repeat['row_failures'] == repeat['exact_zero_row_failures'] == 0)
            check(key + '_' + name + '_zero_and_outlier_policy', row['diagnostic_only'] and row['acceptance_thresholds_changed'] is False and
                  row['max_retained_rows'] == 64 and len(row['retained_rows']) <= 64 and row['reference_zero_failures'] ==
                  row['reference_zero_first_position_failures'] == row['reference_zero_other_position_failures'] == 0 and
                  metric['legacy_1e6_pair_diagnostic_only'] is None)
            metrics[name] = metric
            screens.append(precision['passed'])
        check(key + '_all_four_components', set(metrics) == {'Y', 'gQ', 'gK', 'gV'})
        jobs[key] = dict(scope=scope, card=card, job_label=label, AP=ap_pin, MF=mf_pin,
            job=pin(d / 'job.json'), launch=pin(d / 'launch.json'), receipt=pin(d / 'receipt.json'), runtime_report=pin(report_path),
            GPU=ap['GPU'], started_utc=launch['started_utc'], finished_utc=receipt['finished_utc'],
            outer_queue_wall_seconds=receipt['wall_seconds'], whole_worker_seconds=report['whole_worker_seconds'],
            operation_precision_screen_passed=True, represented_input_metadata=metadata_pin, original_reference_AP=original_ap_pin,
            retained_reference_producer=producer_pin, retained_reference=reference,
            represented_inputs={n: metadata['tensors'][n] for n in expected_shapes},
            reference_scope=producer['FP32_reference_scope'], historical_producer_status=producer['status'],
            parity_prelude=prelude, strict_scope=strict, actual_manual_dtype_ledger=variant['actual_manual_dtype_ledger'],
            actual_pack_ledger=variant['actual_pack_ledger'], actual_fused_pack_ledger=variant['actual_fused_pack_ledger'],
            actual_empty_fill_ledger=variant['actual_empty_fill_ledger'], actual_Triton_JIT_ledger=jit,
            metrics=metrics, peak_allocator_bytes=report['peak_allocator_bytes'], artifact_STAT=artifacts, cache_STAT=cache_stat,
            diagnostic_timings=dict(unprofiled_host_seconds=variant['unprofiled_host_seconds_diagnostic'],
                profiled_host_seconds=variant['profiled_host_seconds_diagnostic'], profile=variant['profile'],
                board_energy_joules=variant['board_energy_joules'], energy_scope=variant['energy_scope']),
            all_runtime_qualification_flags=report['qualification'], lease_scope='Actual retained UUID/lease-FD/C0 joins; no live availability claim.',
            PTX_scope='Actual worker checked PTX and reported hashes; this CPU closure did not open PTX/cache binaries.')
    check('all16_screens_and_exact_job_set', len(screens) == 16 and all(screens) and
          set(jobs) == {'local_gpu0', 'local_gpu3', 'global_gpu0', 'global_gpu3'})
    check('no_framework_imports', not any(n == 'torch' or n.startswith(('torch.', 'triton', 'numpy', 'safetensors')) for n in sys.modules))
    check('wall120s', time.monotonic() - started < 120)
    reader_pin = pin(__file__)
    # Explicit reconnaissance duplicate reads above the one-pass closure are retained honestly.
    scout = [admission_path, review_path, H / (P + 'operation-local-admitted-runner-gpu0-v1.json'),
             H / (P + 'operation-local-queue-manifest-gpu0-v1.json'),
             O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/worker/centered-BF16-fused-pack-training-screen.json']
    for scope in ('local', 'global'):
        for card in (0, 3):
            scout += [H / (P + f'operation-{scope}-admitted-runner-gpu{card}-v1.json'),
                      H / (P + f'operation-{scope}-queue-manifest-gpu{card}-v1.json'),
                      O / f'sft31_current_attention_generic_fused_pack_{scope}_resume_20261010_gpu{card}_v1/worker/centered-BF16-fused-pack-training-screen.json',
                      Path(json.loads(cache[str(H / (P + f'operation-{scope}-admitted-runner-gpu{card}-v1.json'))])['metadata'][scope]['path'])]
    local_ap = json.loads(cache[str(H / (P + 'operation-local-admitted-runner-gpu0-v1.json'))])
    scout += [H / (P + 'operation-local-admitted-runner-gpu0-v1.json'), Path(local_ap['metadata']['local']['path']),
              Path(local_ap['retained_reference_producer']['path']), Path(local_ap['original_reference_AP']['path']),
              Path(local_ap['capture_provenance']['path']), proof_path,
              H / 'sft31-current-attention-deterministic-empty-fill-resume-20261010-readout-source-v1.py',
              H / 'sft31-current-attention-centered-BF16-fused-dS-pack-resume-20261010-readout-source-v1.py']
    # First draft incorrectly required NUMEXPR in queue environment; the queue declares
    # OMP/MKL/OPENBLAS only. That reader assertion failed before any archive read.
    failed_attempt = [admission_path, review_path, proof_path,
        *[Path(ref['path']) for ref in review['reviewed_sources'].values()],
        H / (P + 'operation-local-admitted-runner-gpu0-v1.json'),
        H / (P + 'operation-local-queue-manifest-gpu0-v1.json'),
        O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/job.json',
        O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/launch.json',
        O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/receipt.json',
        O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/worker/centered-BF16-fused-pack-training-screen.json']
    failed_bytes = sum(p.stat().st_size for p in set(failed_attempt))
    first_ap = json.loads(cache[str(H / (P + 'operation-local-admitted-runner-gpu0-v1.json'))])
    first_mf = json.loads(cache[str(H / (P + 'operation-local-queue-manifest-gpu0-v1.json'))])
    first_dir = O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1'
    failed_second = set(failed_attempt) | {H / (P + 'operation-local-prepare-runner-gpu0-v1.json'),
        Path(first_ap['metadata']['local']['path']), Path(first_ap['original_reference_AP']['path']),
        Path(first_ap['retained_reference_producer']['path'])} | {Path(p) for p in first_ap['source_sha256']} | {
        Path(p) for p in first_mf['source_sha256']} | {first_dir / 'sources' / digest for digest in first_mf['source_sha256'].values()}
    failed_second_bytes = sum(p.stat().st_size for p in failed_second)
    failed_second_archive_bytes = sum(p.stat().st_size for p in failed_second if p.parent == first_dir / 'sources')
    scout += [H / (P + 'operation-local-admitted-runner-gpu0-v1.json'),
              H / (P + 'operation-local-queue-manifest-gpu0-v1.json'),
              O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/launch.json',
              O / 'sft31_current_attention_generic_fused_pack_local_resume_20261010_gpu0_v1/receipt.json']
    scout += [H / (P + 'operation-local-admitted-runner-gpu0-v1.json'), Path(first_ap['original_reference_AP']['path']),
              Path(first_ap['retained_reference_producer']['path']), Path(first_ap['original_reference_AP']['path'])]
    scout_bytes = sum(p.stat().st_size for p in scout)
    output = H / (P + 'operation-actual-readout-v1.json')
    decision = H / (P + 'operation-actual-readout-v1.md')
    check('new_owned_outputs_only', not output.exists() and not decision.exists())
    result = dict(schema='generic_fused_pack_four_actual_retained_operation_closure_v1', passed=True,
        operation_precision_screen_passed=True, qualification_scope='Operation only: retained T1924 local/global represented BF16 inputs and incoming gO on SM89/SM120.',
        qualification=dict(numerical_learner=False, pilot=False, training_quality=False, performance=False, sustained=False, hardware_limit=False),
        created_utc=datetime.now(timezone.utc).isoformat(), root_admission=pin(admission_path), root_review=pin(review_path),
        source_proof=pin(proof_path), source_proof_replayed=False, jobs=jobs, source_current_archive_joins=source_joins,
        source_and_metadata_pins=pins, checks=checks, checks_count=len(checks), source_reader=reader_pin,
        read_accounting=dict(unique_closure_files=len(cache), unique_closure_logical_bytes=sum(map(len, cache.values())),
            source_and_archives_each_named_path_read_once_in_closure=True, JSON_reuses_read_bytes=True,
            schema_reconnaissance_read_calls=len(scout), schema_reconnaissance_logical_bytes=scout_bytes,
            retained_reader_draft_failure=dict(error='AssertionError: local_gpu0_command_workspace_threads_UUID_leases',
                cause='Reader demanded undeclared NUMEXPR queue field; actual OMP/MKL/OPENBLAS contract corrected.',
                logical_bytes=failed_bytes, archive_bytes=0, trace_or_payload_bytes=0, elapsed_seconds_unknown=True),
            retained_reader_second_draft_failure=dict(error="KeyError: metadata", cause='Retained AP uses capture_join.metadata; exact actual field corrected.',
                logical_bytes=failed_second_bytes, archive_bytes=failed_second_archive_bytes, trace_or_payload_bytes=0, elapsed_seconds_unknown=True),
            total_logical_bytes_including_reconnaissance=sum(map(len, cache.values())) + scout_bytes + failed_bytes + failed_second_bytes,
            actual_trace_tensor_reference_cache_contents_read_bytes=0, physical_disk_bytes_unknown=True),
        wall_seconds=time.monotonic() - started,
        VmHWM_KiB=int(next(line.split()[1] for line in Path('/proc/self/status').read_text().splitlines() if line.startswith('VmHWM:'))),
        limits=dict(CPU=44, math_threads=1, CUDA_VISIBLE_DEVICES='', address_space_bytes=4 * 2**30,
            wall_seconds=120, logical_closure_bytes=64 * 2**20, per_file_bytes=16 * 2**20, report_bytes=2 * 2**20),
        unknowns=['Full-model numerical and training-quality qualification', 'Controlled operation/learner speedup',
                  'Common-boundary sustained energy and useful MFU', 'DRAM/PCIe/P2P bandwidth',
                  'Accuracy of reused independent FP32 references relative to a higher-precision oracle',
                  'Generic variable-T GPU qualification outside these retained T1924 cases'],
        scope='No new GPU, reference, numerical-policy, proof, learner or trace work. Historical stricter reference failures remain retained diagnostics.')
    encoded = json.dumps(result, indent=2, sort_keys=True) + '\n'
    check('report2MiB', len(encoded.encode()) <= 2 * 2**20)
    output.write_text(encoded)
    rows = []
    for job in jobs.values():
        phase = job['diagnostic_timings']['profile']['phases']
        rows.append(f"| {job['scope']} | {job['card']} | {phase['attention_forward']['GPU_kernel_and_transfer_union_seconds']*1000:.3f} | {phase['attention_backward']['GPU_kernel_and_transfer_union_seconds']*1000:.3f} | {job['peak_allocator_bytes']} |")
    decision.write_text('\n'.join(['# Generic fused-pack retained-operation closure', '',
        'All four C0/source/AP/MF/current-archive closures pass. All16 predeclared Y/gQ/gK/gV screens and exact repetitions pass with zero coordinate, row and exact-zero failures. Same-kernel182-element high/low-bit parity, actual3.7.1 compiler/three-specialization/architecture checks, local960/global624mm, fused64/16, four fill entries/restorations, strict flags, fit and cleanup pass.', '',
        '| Scope | GPU | FW GPU union ms | BW GPU union ms | Peak allocator B |',
        '|---|---:|---:|---:|---:|', *rows, '',
        'These are profiled retained-operation diagnostics with setup/parity/compilation outside the second-operation profile. Host uncovered spans are incompletely attributed. This is not a matched speedup or a complete learner/quality/MFU qualification. Incoming fill=True was restored on all four jobs; incomingFalse support remains the reused CPU proof.', '',
        'Reference joins use exact represented BF16 Q/K/V and incominggO metadata plus retained producer/FP32-reference identities. No payload was opened or reference regenerated. Historical stricter/native reference failures are not waived; independentFP32 oracle limitations remain. Variable-T source support does not earn unseen GPU-case qualification.', '',
        f'Closure logical reads: {result["read_accounting"]["unique_closure_logical_bytes"]}B once per named path; metadata/source reconnaissance duplicates {scout_bytes}B retained separately. Rawtrace, tensor, reference and cache contents read0B. No physical disk-traffic claim.', '',
        f'[Actual readout]({output}) · [Root admission]({admission_path}) · [Root review]({review_path})', '',
        'Root may use this operation-only prerequisite for a separately admitted genuine-Adam learner screen. Numerical learner, pilot, quality, controlled speed, sustained and hardware-limit flags remain false.']) + '\n')
    print(json.dumps(dict(passed=True, operation_precision_screen_passed=True, checks=len(checks),
        readout=dict(path=str(output), bytes=len(encoded.encode()), sha256=hashlib.sha256(encoded.encode()).hexdigest()),
        decision=dict(path=str(decision), bytes=decision.stat().st_size, sha256=hashlib.sha256(decision.read_bytes()).hexdigest()),
        reader=reader_pin, read_accounting=result['read_accounting'], wall_seconds=result['wall_seconds'], VmHWM_KiB=result['VmHWM_KiB'], timing_rows=rows)))


if __name__ == '__main__':
    main()
