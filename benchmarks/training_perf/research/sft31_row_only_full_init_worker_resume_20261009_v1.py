"""Held original full factory loader pair: row-first decode only; no training."""
import argparse
import ctypes
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import resource
import secrets
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / 'models/gemma-4-31b-it-qat-w4a16-ct'
STEM = 'sft31-row-only-full-init-resume-20261009-'
PREP = HERE / (STEM + 'preparation-v1.json')
AP = HERE / (STEM + 'admitted-plan-v1.json')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False); stream.write('\n')


def admission():
    prep, plan = read(PREP), read(AP)
    require(set(plan) == set(prep) | {'root_source_admission'} and prep['default_off'] is True
        and prep['dispatch_allowed'] is False and plan['default_off'] is False
        and plan['dispatch_allowed'] is True, 'Explicit full loader pair root admission')
    require(all(plan[k] == value for k, value in prep.items()
        if k not in ('default_off', 'dispatch_allowed', 'source_sha256')), 'Protected loader/state/resource contract')
    link = plan['root_source_admission']
    require(plan['source_sha256'] == {**prep['source_sha256'], str(PREP): sha(PREP), link['path']: link['sha256']}, 'Exact root source closure')
    for path, digest in plan['source_sha256'].items():
        require(sha(path) == digest, 'Frozen source changed: ' + path)
    return plan


def proc_envelope():
    values = {}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmSize:', 'VmPeak:', 'VmRSS:', 'VmHWM:')):
            key, value = line.split(':', 1); values[key + '_bytes'] = int(value.split()[0]) * 1024
    return {'pid': os.getpid(), 'monotonic_ns': time.monotonic_ns(),
        'RLIMIT_AS_bytes': list(resource.getrlimit(resource.RLIMIT_AS)), **values}


def state_proof(policy, mesh, torch):
    from torch.distributed.tensor import DTensor, Shard
    selected = [m for m in policy.modules() if hasattr(m, '_actor_native_marlin_spec')]
    require(len(selected) == 410 and len(policy.text_model.layers) == 60 and mesh.size() == 6,
        'Original full60/410-projection topology')
    managed = set()
    for module in [*policy.text_model.layers, policy]:
        for group in module._get_fsdp_state()._fsdp_param_groups:
            managed.update((id(p._module_info.module), p._module_info.param_name) for p in group.fsdp_params)
    require(sum((id(m), 'weight') in managed for m in selected) == 410,
        'Frozen FSDP ownership unchanged; no ignored-owner optimization')
    require(policy.lm_head.weight is policy.text_model.embed_tokens.weight, 'Original tied head identity')
    rows, aliases, seen, payload_bytes = {}, {}, {}, 0
    items = [(name, p, 'parameter') for name, p in policy.named_parameters(remove_duplicate=False)]
    items += [(name, p, 'buffer') for name, p in policy.named_buffers(remove_duplicate=False)]
    for name, value, kind in items:
        if id(value) in seen:
            aliases[name] = seen[id(value)]; continue
        seen[id(value)] = name
        require(not value.is_meta and (kind != 'parameter' or value.dtype == torch.bfloat16), 'Original loaded dtype/meta state')
        require(not value.requires_grad or 'lora_' in name, 'Original frozen training boundary')
        local = value.to_local().detach() if isinstance(value, DTensor) else value.detach()
        require(local.device == torch.device('cuda', torch.cuda.current_device()) and local.is_contiguous(), 'Loaded local CUDA contiguous state')
        record = {'kind': kind, 'shape': list(value.shape), 'stride': list(value.stride()),
            'local_shape': list(local.shape), 'local_stride': list(local.stride()), 'dtype': str(value.dtype),
            'requires_grad': value.requires_grad, 'DTensor': isinstance(value, DTensor),
            'placements': [str(p) for p in value.placements] if isinstance(value, DTensor) else None,
            'mesh_shape': list(mesh.shape) if isinstance(value, DTensor) else None}
        if hasattr(value, 'placements'):
            require(value.placements == (Shard(0),) and value.device_mesh is mesh, 'Original local/global sharding')
        flat = local.reshape(-1); digest = hashlib.sha256()
        count = max(1, (16 * 2**20) // local.element_size())
        for begin in range(0, flat.numel(), count):
            cpu = flat[begin:begin+count].cpu()
            require(torch.isfinite(cpu).all(), 'Nonfinite loaded state')
            if 'lora_B.weight' in name:
                require(not cpu.ne(0).any(), 'Original seed7 LoRA B zero state')
            raw = cpu.view(torch.uint8).numpy(); digest.update(memoryview(raw)); payload_bytes += raw.nbytes
            del raw, cpu
        record['local_raw_sha256'] = digest.hexdigest(); rows[name] = record
        del local, flat
    require(sum(p.requires_grad for p in policy.parameters()) == 220, 'Original 220 LoRA matrices')
    require('lm_head.weight' in aliases and aliases['lm_head.weight'] == 'text_model.embed_tokens.weight', 'Original head alias state')
    return {'rows': rows, 'aliases': aliases, 'managed_frozen_projection_count': 410,
        'LoRA_matrix_count': 220, 'local_bytes_streamed_once': payload_bytes,
        'hash_scope': 'All distinct parameters and persistent/nonpersistent buffers, bounded16MiB CPU chunks; exact state diagnostic for arithmetic-preserving loader only.'}


def rank_run(mode, output):
    plan = admission(); config = read(output / 'config.json')
    parent = os.getppid()
    require(parent > 1 and ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) == 0
        and os.getppid() == parent, 'Rank parent-death binding')
    rank = int(os.environ['LOCAL_RANK'])
    require(int(os.environ['WORLD_SIZE']) == 6 and os.environ['CUDA_VISIBLE_DEVICES'].split(',') == config['uuids'], 'Allsix canonical leased UUIDs')
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    write(output / f'rank{rank}.boot.json', {'token': config['token'], 'rank': rank, 'pid': os.getpid(),
        'pgid': os.getpgrp(), 'proc_start_ticks': int(fields[19])})
    initial_envelope = proc_envelope()
    import torch
    import torch.distributed as dist
    torch.set_num_threads(3); torch.set_num_interop_threads(1); torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl', timeout=timedelta(seconds=120), device_id=torch.device('cuda', rank))
    sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'benchmarks'), str(HERE)]
    try:
        import qat_actor_native_marlin_linear_v4 as native
        native.disable_native_marlin_cpu_mirror(); native.enable_native_marlin_cpu_input_layout_cache()
        import qat_bf16_recomputed_policy_v1 as original
        import qat_bf16_recomputed_policy_v25 as factory
        import sft31_row_first_loader_facade_resume_20261009_v1 as row_first
        require('_LAYER_BACKWARD_OWNER' not in native.__dict__, 'Unmodified current native arithmetic; no owner selector')
        selected = row_first.setup(original, factory) if mode == 'candidate' else factory
        dist.barrier(); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
        began = time.monotonic_ns()
        policy = selected.make_policy(BASE)
        policy, mesh = selected.init_policy(policy, BASE)
        torch.cuda.synchronize(); ended = time.monotonic_ns()
        setup_peak = torch.cuda.max_memory_allocated()
        require(setup_peak <= plan['resources']['Torch_peak_bytes_per_GPU'], 'Declared full-init Torch memory bound')
        # State D2H/checks happen after timing. They must not inflate the initializer measurement.
        proof = state_proof(policy, mesh, torch)
        require(proc_envelope()['RLIMIT_AS_bytes'] == initial_envelope['RLIMIT_AS_bytes'], 'Inherited GPU VA policy changed')
        write(output / f'rank{rank}.result.json', {'status': 'FULL_ORIGINAL_FACTORY_ROW_ONLY_INITIALIZER_STATE_CAPTURED',
            'rank': rank, 'mode': mode, 'init_begin_monotonic_ns': began, 'init_end_monotonic_ns': ended,
            'init_seconds': (ended-began)/1e9, 'setup_Torch_peak_bytes': setup_peak, 'state_proof': proof,
            'startup_envelope': initial_envelope, 'final_envelope': proc_envelope(),
            'native_calls': native.cache_readout(), 'owner_unchanged': True, 'forward_calls': 0,
            'LoRA_seed': 7, 'LoRA_seed_math_source_preserved': True,
            'training_quality': 'UNMEASURED', 'performance_promotion': False})
    finally:
        dist.destroy_process_group()


def controller(output):
    plan = admission()
    sys.path.insert(0, str(HERE))
    import pm_sft_controller_v1 as lifetime
    from gpu_queue import LAB, sample
    uuids = os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',')
    require(uuids == list(lifetime.UUIDS), 'Canonical GPUs0–5; GPU6 excluded')
    descriptors = lifetime.inherited_leases(LAB, uuids); cores = set(os.sched_getaffinity(0))
    require(len(cores) == 18, 'Owned CPU18/math3 resource contract')
    before = sample(LAB)
    require(not before['active_lab_jobs'] and all(all(p['type'] == 'G' for p in g['owners']) for g in before['gpus'].values()), 'No competing compute owner')
    checkpoint = BASE / 'model.safetensors'; stat = checkpoint.stat(); identity = plan['checkpoint_identity']
    require([stat.st_dev,stat.st_ino,stat.st_size,stat.st_mtime_ns] == identity['stat'], 'Original checkpoint stat')
    with checkpoint.open('rb') as stream:
        n = int.from_bytes(stream.read(8), 'little'); require(0 < n <= 16*2**20, 'Bounded checkpoint header')
        require(hashlib.sha256(stream.read(n)).hexdigest() == identity['header_sha256'], 'Original checkpoint header')
    baseline = {i: before['gpus'][i]['memory_mib'] for i in range(6)}
    output.mkdir(parents=True, exist_ok=False); write(output / 'executed-plan.json', plan)
    started = time.monotonic(); peak_rss = 0; peak_board = {i: 0 for i in range(6)}
    process, active, config = None, None, None
    controller_pid = os.getpid()
    def stop(*_): raise InterruptedError('Full loader pair interrupted')
    signal.signal(signal.SIGTERM, stop); signal.signal(signal.SIGINT, stop)
    try:
        for mode in ('control', 'candidate'):
            active = output / mode; active.mkdir(); config = {'token': secrets.token_hex(24), 'uuids': uuids}
            write(active / 'config.json', config); mode_started = time.monotonic()
            command = [str(ROOT/'benchmarks/.venv/bin/python'), '-m', 'torch.distributed.run', '--standalone', '--nnodes=1', '--nproc-per-node=6',
                str(Path(__file__).resolve()), '--_rank', mode, '--output', str(active)]
            with (active/'log.txt').open('x') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                    pass_fds=tuple(descriptors.values()), start_new_session=True,
                    preexec_fn=lambda: lifetime.child_caps(cores, controller_pid))
                while process.poll() is None:
                    require(time.monotonic()-started < 1380 and time.monotonic()-mode_started < 660, 'Bounded full-init pair deadline')
                    pids = {process.pid}
                    for file in active.glob('rank*.boot.json'):
                        boot = read(file)
                        if boot['token'] == config['token'] and lifetime.descendant(boot['pid'],process.pid): pids.add(boot['pid'])
                    rss = lifetime.process_usage(os.getpid(),cores)[0] + sum(lifetime.process_usage(pid,cores)[0] for pid in pids)
                    peak_rss = max(peak_rss,rss); require(rss <= 196*2**30, 'Aggregate tree RSS196GiB cap')
                    current = sample(LAB); require(not current['active_lab_jobs'], 'Foreign lab operation')
                    for i in range(6):
                        gpu = current['gpus'][i]
                        require(all(p['type']=='G' or p['pid'] in pids for p in gpu['owners']), 'Foreign compute owner')
                        peak_board[i] = max(peak_board[i],gpu['memory_mib']-baseline[i])
                        require(peak_board[i] <= 22528, 'NVML increment22GiB cap')
                    require(sum(p.stat().st_size for p in output.rglob('*') if p.is_file()) <= 16*2**20, 'Retained receipt16MiB bound')
                    time.sleep(.5)
            require(process.returncode == 0, 'Actual full loader rank group failed: ' + mode)
            lifetime.stop_rank_groups(active,config,process.pid)
        comparisons=[]
        for rank in range(6):
            a,b=[read(output/mode/f'rank{rank}.result.json') for mode in ('control','candidate')]
            require(a['state_proof']==b['state_proof'], 'Original/candidate entire local state or aliases differ')
            comparisons.append({'rank':rank,'all_state_and_aliases_exact':True,
                'control_init_seconds':a['init_seconds'],'candidate_init_seconds':b['init_seconds']})
        write(output/'result.json', {'status':'FULL_ROW_ONLY_LOADER_STATE_EXACT_PAIR_CAPTURED','comparisons':comparisons,
            'max_control_init_seconds':max(r['control_init_seconds'] for r in comparisons),
            'max_candidate_init_seconds':max(r['candidate_init_seconds'] for r in comparisons),
            'order':['control','candidate'],'page_cache_or_repeatability_controlled':False,
            'peak_summed_tree_RSS_bytes':peak_rss,'peak_board_increment_MiB':peak_board,
            'controller_seconds':time.monotonic()-started,'owner_unchanged':True,'forward_calls':0,
            'scope':'Exact all-parameter/buffer/local/global/seed/head state and startup diagnostic only. Single order-biased pair cannot promote a performance best, infer PCIe counters or qualify training quality.'})
    finally:
        if process is not None:
            if active and config: lifetime.stop_rank_groups(active,config,process.pid)
            lifetime.stop(process)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--run',action='store_true'); p.add_argument('--plan',type=Path)
    p.add_argument('--_rank',choices=('control','candidate')); p.add_argument('--output',type=Path); a=p.parse_args()
    if not a.run and not a._rank:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(a.output and (a._rank or a.plan==AP), 'Exact root-admitted output/plan route')
    if a._rank: rank_run(a._rank,a.output)
    else: controller(a.output)


if __name__=='__main__': main()
