"""Current selected AV SFT at the existing PM energy boundaries; default off."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import signal
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from e2b_compact_sft_resume_20261008 import load, sha
from e2b_selected_pm_rank_resume_20261008 import install_boundaries, require
from pm_sft_pcie_controller_v1 import descendant
from pm_sft_pcie_rank_v1 import write
import e2b_sft_critical_path_av_cache_config_resume_20261008 as cache


def argument_vector(plan, output):
    return [value.replace('{output}', str(output)) for value in plan['sft_arguments']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"status":"DEFAULT_OFF","framework_imports":0,"GPU_calls":0}')
        return
    require(args.plan and args.output, 'Exact controller plan/output required')
    plan = json.loads(args.plan.read_text())
    config_path = args.output / 'pm_sync/config.json'
    deadline = time.monotonic() + 3
    while not config_path.exists() and time.monotonic() < deadline:
        time.sleep(.02)
    config = json.loads(config_path.read_text())
    rank = int(os.environ['LOCAL_RANK'])
    require(plan['schema'] == 'e2b_selected_AV_all6_PM_preparation_v1'
            and plan['dispatch_admitted'] is True and plan['default_off'] is False
            and os.environ.get('WORLD_SIZE') == '6' and 0 <= rank < 6
            and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['uuids']
            and config['selected_plan'] == str(args.plan.resolve())
            and config['selected_plan_sha256'] == sha(args.plan)
            and config['rank_adapter_sha256'] == sha(__file__)
            and config['output'] == str(args.output.resolve())
            and config['uuids'] == plan['uuids'] and config['repetition'] == 1,
            'Current all-six PM source/controller contract differs')
    require(os.getppid() == config['trainer_PID'] and descendant(os.getpid(), config['controller_PID'])
            and sorted(os.sched_getaffinity(0)) == config['trainer_cpu_cores'],
            'Actual rank must descend from this admitted controller/trainer')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source changed: ' + path)
    parent = os.getppid()
    import ctypes
    require(ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
            and os.getppid() == parent, 'Rank parent-death guard failed')
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    write(args.output / f'pm_sync/rank{rank}.boot.json', dict(token=config['token'], rank=rank,
        pid=os.getpid(), pgid=os.getpgrp(), proc_start_ticks=int(fields[19]),
        selected_plan_sha256=sha(args.plan)))
    import torch
    import selective_checkpointing
    torch.cuda.set_device(rank)
    require(list(torch.cuda.get_device_capability(rank)) == ([12, 0] if rank in (0, 1, 5) else [8, 9]),
            'Original architecture assignment differs')
    original_configure = selective_checkpointing.configure
    configure_calls = 0
    metadata = None
    boundary = []
    patched = []
    delegated = Counter()
    completed = False
    began = time.monotonic()

    def configure(text, mode):
        nonlocal configure_calls, metadata
        configure_calls += 1
        require(configure_calls == 1 and mode == 'mlp_window_capacity', 'Exactly one original cache factory')
        result = (cache.configure(text, mode, plan['cache_source'], plan['source_sha256'][plan['cache_source']])
                  if rank in (0, 1, 5) else original_configure(text, mode))
        metadata = result[1]
        return result

    def selected_load(path, name):
        path = str(path)
        delegated[path] += 1
        module = load(path, name)
        if path == plan['sft_worker']:
            require(not boundary and module.main.__code__.co_filename == path,
                    'Exactly one unchanged original SFT load')
            state, original = install_boundaries(module, config, args.output / 'pm_sync', rank, plan['uuids'])
            boundary.append((module, state, original))
        elif path in [plan[key] for key in ('softmax_entry', 'norm_entry', 'composition_entry', 'compact_wrapper', 'pointer_wrapper')]:
            patched.append((module, module.load))
            module.load = selected_load
        return module

    try:
        selective_checkpointing.configure = configure
        wrapper = selected_load(plan['softmax_entry'], '_e2b_current_AV_PM_softmax')
        sys.argv = [plan['softmax_entry'], '--run', '--plan', str(args.plan),
                    '--softmax-arm', 'forward_interleave', '--output', str(args.output)]
        wrapper.main()
        require(len(boundary) == 1 and boundary[0][1]['completed'] and delegated[plan['sft_worker']] == 1,
                'Original update1 boundaries and sole SFT delegation required')
        require(configure_calls == 1 and metadata is not None, 'Actual cache factory missing')
        if rank in (0, 1, 5):
            av = metadata['attention_av_cache']
            require(av['counts']['saved_calls'] == av['counts']['reused_calls'] == len(av['records']) == 70,
                    'Two original passes of 35 cached AV outputs required')
        require(time.monotonic() - began <= 150, 'Native trainer150s bound')
        completed = True
        if rank == 0:
            path = args.output / 'result.json'
            result = json.loads(path.read_text())
            result.update(diagnostic_timing=True, pm_capture_scope='All-six devicewide contained update1 intervals')
            path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    finally:
        selective_checkpointing.configure = original_configure
        for worker, state, original in boundary:
            worker.BoardEnergy.snapshot = original
        for module, original in reversed(patched):
            module.load = original
        witness = dict(schema='e2b_selected_AV_all6_PM_rank_runtime_v1', rank=rank, PID=os.getpid(),
            completed=completed, plan_sha256=sha(args.plan), entry_sha256=sha(__file__),
            original_SFT_source_sha256=sha(plan['sft_worker']), original_SFT_source_forks=0,
            original_SFT_delegations=delegated[plan['sft_worker']], delegation_counts=dict(delegated),
            controller_PID=config['controller_PID'], trainer_PID=config['trainer_PID'],
            boundary=boundary[0][1] if boundary else None, configure_calls=configure_calls,
            candidate_active=rank in (0, 1, 5), cache_configuration=metadata,
            original_configure_restored=selective_checkpointing.configure is original_configure,
            BoardEnergy_snapshot_restored=all(worker.BoardEnergy.snapshot is original for worker, state, original in boundary),
            loader_methods_restored=all(module.load is original for module, original in patched),
            actual_original_SFT_arguments=argument_vector(plan, args.output),
            CPU_affinity=sorted(os.sched_getaffinity(0)), capability=list(torch.cuda.get_device_capability(rank)),
            UUID=str(torch.cuda.get_device_properties(rank).uuid),
            NCCL_closed=not torch.distributed.is_initialized(), wall_seconds=time.monotonic() - began,
            original_attention_arithmetic_changed=False, tensor_clones=0, tensor_captures=0,
            Kineto_enabled=False, performance_evidence=False, quality_evidence=False, automatic_promotion=False)
        write(args.output / f'AV-all6-PM-runtime-rank{rank}.json', witness)


if __name__ == '__main__':
    main()
