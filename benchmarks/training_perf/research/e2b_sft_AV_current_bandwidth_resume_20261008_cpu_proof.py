"""CPU-only source/fixture checks and held packet builder for current AV PM."""
import argparse
import ast
import copy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import resource
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(HERE), str(HERE.parent)]
PREFIX = 'e2b_sft_AV_current_bandwidth_resume_20261008'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build-packet', action='store_true')
    args = parser.parse_args()
    began = time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS, (2 * 2**30, 2 * 2**30))
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('CPU proof120s bound')))
    signal.alarm(120)
    assert len(os.sched_getaffinity(0)) == 1 and not os.environ.get('CUDA_VISIBLE_DEVICES')
    import e2b_sft_AV_current_bandwidth_resume_20261008_controller as controller
    import e2b_sft_AV_current_bandwidth_resume_20261008_readout as reader
    import e2b_sft_AV_current_bandwidth_resume_20261008_rank as rank
    checks = []
    def check(value, label):
        if not value:
            raise AssertionError(label)
        checks.append(label)
    def rejected(function, label):
        try:
            function()
        except (ValueError, AssertionError, KeyError):
            checks.append(label)
            return
        raise AssertionError(label)
    check(not any(name == 'torch' or name.startswith('torch.') for name in sys.modules), 'Import closure has no Torch')
    scripts = [HERE / (PREFIX + suffix) for suffix in ('_controller.py', '_rank.py', '_readout.py', '_cpu_proof.py')]
    for source in scripts:
        ast.parse(source.read_text())
        check(True, source.name + ' AST')
    base_plan_path = HERE / 'e2b-sft-av-cache48-resume-20261008-av-preparation-v2.json'
    base_plan = json.loads(base_plan_path.read_text())
    for name, digest in base_plan['source_sha256'].items():
        check(controller.base.sha(name) == digest, 'Original AV source pin: ' + str(Path(name).relative_to(ROOT)))
    reference_path = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_av_cache48_resume_20261008_av_v3_r48/worker/result.json'
    reference = json.loads(reference_path.read_text())
    check(controller.base.sha(reference_path) == 'df40bae1ba04ee9a7476e7d5fefbe1d1c3f20bae93ad9af11a80c73c312d2715', 'Actual qualified current AV48 full result pinned')
    candidate = copy.deepcopy(reference)
    candidate['diagnostic_timing'] = True
    candidate['full_adapter_export'] = False
    for value in candidate['per_rank']:
        value['rows'] = value['rows'][:2]
    checked_rows = reader.rows(candidate, reference)
    check(checked_rows['all12_first_two_rows_exact'], 'Reader admits original retained all12 warmup/update1 rows')
    for name in reader.ROW_KEYS:
        changed = copy.deepcopy(candidate)
        value = changed['per_rank'][3]['rows'][1][name]
        changed['per_rank'][3]['rows'][1][name] = value + 'changed' if isinstance(value, str) else float(value) + 1
        rejected(lambda: reader.rows(changed, reference), 'Reader rejects changed row: ' + name)
    changed = copy.deepcopy(candidate)
    changed['per_rank'][2]['initial_adapter_sha256'] = '0' * 64
    rejected(lambda: reader.rows(changed, reference), 'Reader rejects different initial adapter')
    changed = copy.deepcopy(candidate)
    changed['diagnostic_timing'] = False
    rejected(lambda: reader.rows(changed, reference), 'Reader rejects timing relabel')
    changed = copy.deepcopy(candidate)
    changed['per_rank'].pop()
    rejected(lambda: reader.rows(changed, reference), 'Reader rejects missing rank')
    old_job = ROOT / 'benchmarks/results/training_perf/gpu_queue/jobs/e2b_sft_resume_20261008_pm_gpu2_v1'
    old_pm = old_job / 'worker/pm'
    old_receipt = reader.read(old_pm / 'receipt.json')
    raw = reader.bounded_jsonl(old_pm / 'capture.jsonl')
    samples = reader.strict.five.validate_raw_five(raw)
    _, summary, config = reader.strict.capture_integrity(reader.strict.five.projected_dram(raw))
    check(summary == old_receipt['counter_summary'] and config['num_passes'] == 1,
          'Existing successful actual GPU2 five-counter raw fixture admitted without GPU')
    alignment = reader.strict.clock_alignment(raw)
    window = reader.strict.rank_window(old_receipt['rank_starts'][2], old_receipt['rank_stops'][2])
    counters = reader.strict.contained_five(samples, window, alignment)
    published = reader.read(HERE / 'e2b-sft-resume-20261008-pm-gpu2-readout.json')
    check(counters == published['covered_update'], 'Shared contained five-counter arithmetic reproduces published actual GPU2 readout')
    for field in ('metric_values_bytes', 'start_cpu_ns'):
        mutated = copy.deepcopy(raw)
        row = next(value for value in mutated if value['type'] == 'sample' and value['index'] == 1)
        if field == 'metric_values_bytes':
            row[field][4] += 512
            rejected(lambda: reader.strict.five.validate_raw_five(mutated), 'Raw reader rejects changed PCIe column')
        else:
            row[field] += 1
            rejected(lambda: reader.strict.capture_integrity(reader.strict.five.projected_dram(mutated)), 'Raw reader rejects changed finalized timestamp')
    attachment_path = HERE / 'pm-sft-pcie-collector-v3-attachment-v1.json'
    attachment = reader.read(attachment_path)
    for name, digest in attachment['runtime_required_sha256'].items():
        check(controller.base.sha(name) == digest, 'Original unchanged PM runtime pin: ' + Path(name).name)
    offline_paths = []
    for chip in ('ad102', 'gb202'):
        path = HERE / f'pm_pcie_collector_v3_build/offline-{chip}.jsonl'
        offline_paths.append(path)
        ledger = reader.bounded_jsonl(path)
        settings = [row for row in ledger if row['type'] == 'config']
        names = ([f'dram__bytes_{suffix}.sum' for suffix in ('read', 'write')] if chip == 'ad102'
                 else [f'dram__bytes_op_{suffix}.sum' for suffix in ('read', 'write')])
        names += ['dram__bytes.sum', 'pcie__read_bytes.sum', 'pcie__write_bytes.sum']
        check(len(settings) == 1 and settings[0]['num_passes'] == 1
              and settings[0]['availability_verified_on_device'] is False,
              chip + ' CPU scheduler supports one-pass without claiming actual device availability')
        check([row['name'] for row in ledger if row['type'] == 'metric'] == names,
              chip + ' five declared architecture-specific metric names')
    text = Path(base_plan['sft_worker']).read_text()
    anchors = rank.install_boundaries.__globals__['boundary_lines'](text)
    phase_lines = rank.install_boundaries.__globals__['phase_lines'](text)
    check(set(anchors) == {'start', 'stop'} and set(phase_lines.values()) == {'forward_start', 'forward_end', 'backward_start', 'backward_end'},
          'Actual original SFT has unique unchanged energy/phase anchors')
    check('compile(' not in rank.HERE.joinpath(PREFIX + '_rank.py').read_text(), 'Current rank does not source-fork original SFT')
    wanted = controller.command(Path('/plan'), Path('/output'))
    check(wanted.index('--') < wanted.index('--run') and wanted[wanted.index('--') + 1] == str(controller.ENTRY),
          'Torchrun separator precedes worker --run')
    # Exercise the installed AST-defined torchrun parser without importing Torch.
    torchrun = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/run.py'
    tree = ast.parse(torchrun.read_text())
    body = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == 'get_args_parser')
    import argparse as std_argparse
    required_names = {node.id for node in ast.walk(body) if isinstance(node, ast.Name)}
    from enum import Enum
    namespace = {'ArgumentParser': std_argparse.ArgumentParser, 'argparse': std_argparse, 'REMAINDER': std_argparse.REMAINDER,
                 'Action': std_argparse.Action, 'os': os, 'Enum': Enum}
    action_path = torchrun.parent / 'argparse_util.py'
    action_nodes = [node for node in ast.parse(action_path.read_text()).body
                    if isinstance(node, ast.ClassDef) and node.name in ('env', 'check_env')]
    check(len(action_nodes) == 2, 'Actual installed argparse env/check_env classes')
    exec(compile(ast.Module(body=action_nodes, type_ignores=[]), str(action_path) + ':CPU_actions_only', 'exec'), namespace)
    binding_path = torchrun.parents[1] / 'numa/binding.py'
    enum_node = next(node for node in ast.parse(binding_path.read_text()).body
                     if isinstance(node, ast.ClassDef) and node.name == 'AffinityMode')
    exec(compile(ast.Module(body=[enum_node], type_ignores=[]), str(binding_path) + ':CPU_enum_only', 'exec'), namespace)
    namespace['_AffinityMode'] = namespace['AffinityMode']
    for name in ('logging',):
        if name in required_names:
            namespace[name] = __import__(name)
    exec(compile(ast.Module(body=[body], type_ignores=[]), str(torchrun) + ':CPU_parser_only', 'exec'), namespace)
    parsed = namespace['get_args_parser']().parse_args(wanted[3:])
    check(parsed.training_script == str(controller.ENTRY) and parsed.training_script_args == wanted[wanted.index('--') + 2:],
          'Actual installed torchrun parser routes full current rank argv correctly')
    check(not any(name == 'torch' or name.startswith('torch.') for name in sys.modules), 'Final CPU proof imports no Torch')
    record = dict(schema='e2b_selected_AV_all6_PM_CPU_source_proof_v1', status='PASS',
        created_utc=datetime.now(timezone.utc).isoformat(), checks=checks, check_count=len(checks),
        source_sha256={str(path): controller.base.sha(path) for path in scripts},
        retained_fixture_checks=True, device_availability_on_all6=False, PM_calls=0, GPU_calls=0,
        training_executed=False, framework_imports=0, arithmetic_changed=False,
        CPU_resources=dict(affinity=sorted(os.sched_getaffinity(0)), wall_seconds=time.monotonic() - began,
            peak_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, AS_bytes_max=2 * 2**30))
    with args.output.open('x') as stream:
        json.dump(record, stream, indent=2)
        stream.write('\n')
    if args.build_packet:
        build_packet(base_plan, base_plan_path, reference_path, attachment, attachment_path, scripts, args.output, offline_paths)
    signal.alarm(0)
    print(json.dumps(dict(status='PASS', checks=len(checks), seconds=time.monotonic() - began, packet_prepared=args.build_packet)))


def build_packet(base_plan, base_plan_path, reference, attachment, attachment_path, scripts, proof, offline):
    import e2b_sft_AV_current_bandwidth_resume_20261008_controller as controller
    source = dict(base_plan['source_sha256'])
    source[str(base_plan_path)] = controller.base.sha(base_plan_path)
    source[str(reference)] = controller.base.sha(reference)
    source[str(proof)] = controller.base.sha(proof)
    source[str(attachment_path)] = controller.base.sha(attachment_path)
    for name, digest in attachment['runtime_required_sha256'].items():
        if Path(name).is_relative_to(ROOT):
            source[name] = digest
    for module in list(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name and Path(name).is_relative_to(ROOT / 'benchmarks/training_perf') and Path(name).is_file():
            source[str(Path(name).resolve())] = controller.base.sha(name)
    for path in scripts:
        source[str(path)] = controller.base.sha(path)
    for name in ('pm_byte_readout_v1.py', 'sft_pm_prefix_readout_v5.py', 'pm_pcie_calibration_readout_v1.py', 'sft_pm_pcie_readout_v1.py',
                 'e2b_selected_pm_readout_resume_20261008.py', 'e2b-sft-resume-20261008-pm-gpu2-readout.json'):
        path = HERE / name
        source[str(path)] = controller.base.sha(path)
    source[str(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/run.py')] = controller.base.sha(ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch/distributed/run.py')
    for name in ('distributed/argparse_util.py', 'numa/binding.py'):
        path = ROOT / 'benchmarks/.venv/lib/python3.12/site-packages/torch' / name
        source[str(path)] = controller.base.sha(path)
    assert not any(name.endswith('README.md') or 'optimization-stage-status' in name or 'four-recipe-headroom' in name for name in source)
    external = {name: value for name, value in attachment['runtime_required_sha256'].items() if not Path(name).is_relative_to(ROOT)}
    arguments = list(base_plan['sft_arguments'])
    arguments[arguments.index('--repeats') + 1] = '1'
    arguments.remove('--export-adapters')
    plan = copy.deepcopy(base_plan)
    plan.update(schema='e2b_selected_AV_all6_PM_preparation_v1',
        created_utc=datetime.now(timezone.utc).isoformat(),
        decision='Determine current selected AV update1 devicewide DRAM/PCIe bytes, FW/BW movement and all-six counter support before selecting next bottleneck intervention.',
        sft_arguments=arguments, source_sha256=source, external_runtime_sha256=external,
        controller=str(HERE / (PREFIX + '_controller.py')), rank_adapter=str(HERE / (PREFIX + '_rank.py')),
        reader=str(HERE / (PREFIX + '_readout.py')), job_label=PREFIX + '_all6_v2',
        default_off=True, dispatch_admitted=False, hold_reason='Held for independent root source/lease/resource admission; no agent GPU dispatch.',
        qualification_scope='Two-pass operation diagnosis on current selected AV recipe; source/trajectory exactness and actual counters only; no new speed or quality qualification.',
        evaluation_budget=dict(warmup_passes=1, actual_Adam_updates=1, GPU_count=6, controller_seconds=170,
            trainer_seconds=150, queue_seconds=180, CPU_readout_seconds=110, heldout_calls=0),
        protocol=dict(warmup_batch_index=0, measured_updates=1, measured_batch_indices=[0],
            reset_state_between_measured_batches=False, original_objective_preserved=True,
            two_pass_AV_saved_and_reused_calls_per_SM120=70, same_original49_pass_cache_semantics=True),
        resources=dict(kind='diagnostic', gpus=list(range(6)), cpu_threads=26, worker_threads=4, max_ram_gib=208,
            timeout_seconds=180, max_gpu_memory_mib={'0': 30720, '1': 30720, '2': 23552, '3': 23552, '4': 23552, '5': 30720}),
        PM=dict(collector_attachment=dict(path=str(attachment_path), sha256=controller.base.sha(attachment_path)),
            collector=str(controller.base.COLLECTOR), physical_GPUs=list(range(6)), period_ns=1000000,
            metric_count=5, one_pass_required=True, sampling_seconds_max=15, collection_timeout_seconds=120,
            collection_CPU_logical_cores=2, per_collector_SDK_thread_ceiling=32,
            per_collector_RSS_bytes_max=2**30, per_collector_CPU_seconds_max=120,
            collection_rss_bytes_max=7 * 2**30, collection_cpu_seconds_max=720,
            native_training_rss_bytes_max=201 * 2**30, profiler_setup_delta_bytes_max=32 * 2**20,
            online_actual_device_availability_required=True, simultaneous_all6_support_previously_proven=False,
            offline_supported_architectures=['ad102', 'gb202'],
            scope='Devicewide five counters include observed graphics and native contexts; no subtraction, PCIe wire/cable attribution, or performance claim.'),
        repeatability=dict(reference=dict(path=str(reference), sha256=controller.base.sha(reference)),
            same12_original_rows_required=True, full100_gradient_hashes_per_row_exact=True,
            original_SFT_source_forks=0, same_initial_adapter_hash=True),
        current_support=dict(CPU_scheduling_one_pass_AD102=True, CPU_scheduling_one_pass_GB202=True,
            actual_GPU2_support_previously_proven=True, actual_all6_simultaneous_support=False),
        stop_rules=['Stop and retain failure if any device lacks actual one-pass availability, permission or READY before the shared release.',
            'Require all original12 retained trajectory rows; no candidate promotion or noisy timing comparison.',
            'Retain partial/failed counter archives without filling missing devices or assigning counter values.',
            'All GPUs0–5 exclusive to this diagnostic; GPU6 and unrelated services excluded.'])
    plan['quality_policy'] = 'Diagnostic only; current AV48 existing training-quality evidence is referenced, not independently recomputed or newly claimed.'
    plan['cache_entry'] = str(HERE / (PREFIX + '_rank.py'))
    plan['cache_configuration'] = 'Original c08302 cache configuration on GPUs0/1/5; native GPUs2/3/4; two actual passes, no cache arithmetic change.'
    plan['source_fork'] = 'No SFT source fork; existing PM energy callbacks and current AV context only.'
    prep = HERE / (PREFIX + '-preparation-v1.json')
    controller.base.write(prep, plan)
    cpu = dict(schema='e2b_selected_AV_all6_PM_CPU_preparation_v1', default_off=True, dispatch_admitted=False,
        created_utc=datetime.now(timezone.utc).isoformat(), source_sha256={**source, str(prep): controller.base.sha(prep)},
        job_label=plan['job_label'], operation=None,
        GPU_preparation=dict(path=str(prep), sha256=controller.base.sha(prep)), reference=plan['repeatability']['reference'],
        resources=dict(cpu_threads=1, worker_threads=1, max_RAM_bytes=2 * 2**30, worker_seconds=110, parent_seconds=120),
        reader=plan['reader'], automatic_promotion=False, external_runtime_sha256=external)
    cpu_prep = HERE / (PREFIX + '-readout-preparation-v1.json')
    controller.base.write(cpu_prep, cpu)
    manifest = dict(label=plan['job_label'], **plan['resources'],
        command=[str(ROOT / 'benchmarks/.venv/bin/python'), plan['controller'], '--run', '--plan', str(controller.ADMITTED), '--output', '{output}'],
        environment={}, source_sha256={**source, str(prep): controller.base.sha(prep)},
        decision=plan['decision'], diagnostic_timing=True, dispatch_allowed=False,
        qualification_stage='current_AV_operation_bandwidth_diagnostic_only')
    controller.base.write(HERE / (PREFIX + '-manifest-preparation-v1.json'), manifest)
    status = dict(status='HELD_CPU_QUALIFIED_PACKET',
        GPU_preparation=dict(path=str(prep), sha256=controller.base.sha(prep)),
        CPU_preparation=dict(path=str(cpu_prep), sha256=controller.base.sha(cpu_prep)),
        manifest_preparation=dict(path=str(HERE / (PREFIX + '-manifest-preparation-v1.json')),
            sha256=controller.base.sha(HERE / (PREFIX + '-manifest-preparation-v1.json'))),
        CPU_proof=dict(path=str(proof), sha256=controller.base.sha(proof)), sources=len(source),
        device_availability_all6_proven=False, framework_imports=0, GPU_calls=0, PM_calls=0,
        dispatch_allowed=False, root_independent_review_required=True,
        exact_root_gpu_plan_path=str(controller.ADMITTED),
        exact_root_cpu_plan_path=str(HERE / (PREFIX + '-readout-admitted-plan-v2.json')))
    controller.base.write(HERE / (PREFIX + '-packet-ready-v1.json'), status)


if __name__ == '__main__':
    main()
