"""Default-off six-rank native full60 actual32768 decoder operation worker."""
import argparse
import ast
from contextlib import contextmanager, nullcontext
import ctypes
from datetime import datetime, timedelta, timezone
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import resource
import signal
import struct
import sys
import time
import traceback
from types import MethodType, ModuleType
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREFIX = 'grpo-fullcycle-large-default-20261011-'
PREP = HERE / 'baseline32k-large-sft-sustained-PREP-v1.json'
AP = HERE / 'baseline32k-large-sft-sustained-admitted-v1.json'
ENTRY = Path(__file__).resolve()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def read(path):
    require(Path(path).stat().st_size <= 2**20, 'Bounded metadata record')
    return json.loads(Path(path).read_text())


def write(path, value):
    with Path(path).open('x') as file:
        json.dump(value, file, indent=2, allow_nan=False)
        file.write('\n')


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_plan(prep, plan):
    require(prep['default_off'] is True and prep['dispatch_allowed'] is False
            and plan['default_off'] is False and plan['dispatch_allowed'] is True,
            'Explicit root admission; PREP never executes')
    require(set(plan) == set(prep) | {'root_admission'}
            and all(plan[k] == v for k, v in prep.items() if k not in ('default_off', 'dispatch_allowed')),
            'Exact protected source, operation, resource and default-allocator contract')
    review = plan['root_admission']
    require(set(review) == {'review', 'attempt_id', 'admitted'} and review['admitted'] is True
            and uuid.UUID(hex=review['attempt_id']).hex == review['attempt_id'],
            'Fresh root attempt and retained review witness')
    require(plan['operation'] == dict(recipe='large_sft', layers=list(range(60)), context_cap=32768,
            actual_tokens=[32140,32101,32212,32142,32078,32157],
            hidden_size=5376, backward='original_masked_loss_all220_LoRA',
            graph=False, gate_up_cache=False, inner_MLP_checkpoint=True,
            activation_storage='gpu', allocator='default', optimizer_steps=None, minimum_training_seconds=600,
            norm_storage='single_output_original1024_chunks',unused_shared_KV=False,
            global_target_tokens=2027, learning_rate=1e-5, gradient_clip=1.0), 'Exact real SFT fit scope')
    return plan


def review_sources(plan):
    """Hash-bound root endpoint closure, not a whole installed framework scan."""
    review = plan['root_admission']['review']
    require(set(review) == {'path', 'sha256'}, 'Exact root review reference')
    path = Path(review['path'])
    require(path.is_absolute() and path.is_relative_to(HERE) and path.is_file()
            and not path.is_symlink() and path.stat().st_size <= 2**20,
            'Bounded local root review file')
    raw = path.read_bytes()
    require(len(raw) <= 2**20 and hashlib.sha256(raw).hexdigest() == review['sha256'],
            'Root review bytes pinned')
    additional = json.loads(raw)['additional_source_sha256']
    require(isinstance(additional, dict) and 0 < len(additional) <= 512,
            'Explicit nonempty bounded root-reviewed installed/local source endpoints')
    total = 0
    for name, digest in additional.items():
        endpoint = Path(name)
        require(endpoint.is_absolute() and endpoint.suffix == '.py' and endpoint.is_file()
                and endpoint.stat().st_size <= 2**20 and isinstance(digest, str)
                and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
                'Bounded exact Python source endpoint')
        total += endpoint.stat().st_size
        require(total <= 64*2**20, 'Bounded64MiB installed/local endpoint closure')
        require(name not in plan['source_sha256'] or plan['source_sha256'][name] == digest,
                'No conflicting source identity between PREP and review')
        require(sha(endpoint) == digest, 'Installed/local endpoint changed: ' + name)
    return additional


def admission(path):
    require(Path(path).resolve() == AP, 'Exact held native group operation AP')
    plan = validate_plan(read(PREP), read(path))
    review = plan['root_admission']['review']
    review_sources(plan)
    for name, digest in plan['source_sha256'].items():
        require(Path(name).is_relative_to(ROOT) and sha(name) == digest, 'Source changed: ' + name)
    return plan


def queue_sources(plan):
    review = plan['root_admission']['review']
    return {**plan['source_sha256'], **review_sources(plan), str(PREP): sha(PREP), str(AP): sha(AP), review['path']: review['sha256']}


def rank_leases(output, plan):
    sys.path.insert(0, str(HERE.parent))
    from gpu_queue import LAB
    lease = load(HERE / 'grpo-fullcycle-root-default-20261011-controller-lease-v1.py', 'nested_controller_leases')
    launch = read(output / 'launch.json')
    outer = output.parent
    job, root_launch = read(outer / 'job.json'), read(outer / 'launch.json')
    command = [str(ROOT / 'benchmarks/.venv/bin/torchrun'), '--standalone', '--nproc-per-node=6', '--',
               str(ENTRY), '--run', '--plan', str(AP), '--output', str(output)]
    require(launch['command'] == command and launch['plan_sha256'] == sha(AP)
            and launch['controller_pid'] == root_launch['pid']
            and job['label'] == plan['job_label'] and job['gpus'] == root_launch['gpus'] == list(range(6))
            and root_launch['job_sha256'] == sha(outer / 'job.json')
            and job['source_sha256'] == root_launch['source_sha256'] == queue_sources(plan)
            and root_launch['uuids'] == plan['GPU_UUIDs'], 'Actual source-bound queued all-six controller')
    wanted = {str(LAB / 'lease.lock'): 'READ', **{str(LAB / 'gpu-leases' / (u + '.lock')): 'WRITE'
                                              for u in plan['GPU_UUIDs']}}
    return lease.witness(root_launch, launch, command, wanted)


@contextmanager
def attention_binding(torch, native, registry, candidate):
    original = registry[native.NAME]
    require(original is native.tiled_attention_forward, 'Exact factory25 native attention dispatch')
    core = candidate.create(torch, enabled=True)
    calls = {'forward': {'local': 0, 'global': 0}, 'backward': {'local': 0, 'global': 0}}
    def flags():
        return [torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction]
    @contextmanager
    def strict(phase, window):
        require(flags() == [False] * 5, 'Original outside-attention arithmetic flags')
        torch.use_deterministic_algorithms(True, warn_only=False)
        try:
            yield
            require(flags() == [True, False, False, False, False], 'Unchanged strict attention region')
            calls[phase]['global' if window is None else 'local'] += 1
        finally:
            torch.use_deterministic_algorithms(False, warn_only=False)
    class Centered(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, window):
            ctx.save_for_backward(q, k, v)
            ctx.window = window
            with strict('forward', window):
                return core.forward(q, k, v, window)
        @staticmethod
        @torch.autograd.function.once_differentiable
        def backward(ctx, incoming):
            q, k, v = ctx.saved_tensors
            with strict('backward', ctx.window):
                gradients = core.vjp(q, k, v, incoming, ctx.window)
            return (*gradients, None)
    def forward(module, query, key, value, attention_mask, dropout=0.0,
                scaling=None, is_causal=None, position_bias=None, **kwargs):
        window = module.sliding_window
        require(dropout == 0 and scaling == 1.0 and is_causal is not False and module.is_causal
                and position_bias is None and not kwargs.get('output_attentions', False)
                and isinstance(attention_mask, native.TrainingMask)
                and attention_mask.length == query.shape[2] and query.shape[2] in candidate.LENGTHS and attention_mask.window == window
                and query.shape[1] == key.shape[1] * module.num_key_value_groups,
                'Original full32768 causal/local TrainingMask and GQA contract')
        return Centered.apply(query, key, value, window), None
    registry.register(native.NAME, forward)
    completed = False
    try:
        yield core, calls
        completed = True
    finally:
        if completed:
            require(registry[native.NAME] is forward, 'Owned attention registry identity')
            registry.register(native.NAME, original)
        # Failed autograd/communication processes keep resources until teardown.


def run(plan, output):
    rank = int(os.environ['LOCAL_RANK'])
    require(rank in range(6) and int(os.environ['WORLD_SIZE']) == 6
            and os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') == plan['GPU_UUIDs']
            and os.environ.get('CUBLAS_WORKSPACE_CONFIG') == ':4096:8'
            and not os.environ.get('PYTORCH_ALLOC_CONF') and not os.environ.get('PYTORCH_CUDA_ALLOC_CONF'),
            'Exact all-six default-allocator pre-CUDA environment')
    parent = os.getppid()
    require(parent > 1 and ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0) == 0
            and os.getppid() == parent, 'Bounded rank parent-death teardown')
    config = read(output / 'config.json')
    fields = Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()
    write(output / f'rank{rank}.boot.json', dict(rank=rank, pid=os.getpid(), pgid=os.getpgrp(),
        proc_start_ticks=int(fields[19]), token=config['token']))
    # Controller writes launch just after Popen; bounded race allowance only.
    deadline = time.monotonic() + 3
    while not (output / 'launch.json').exists() and time.monotonic() < deadline:
        time.sleep(.02)
    witness = rank_leases(output, plan)
    write(output / f'rank{rank}.leases.json', witness)
    signal.signal(signal.SIGALRM, lambda *_: (_ for _ in ()).throw(TimeoutError('Native group worker deadline')))
    signal.alarm(plan['cost']['worker_seconds'])
    began = time.monotonic(); phases = []; phase = 'framework_startup'; runtime = state = None
    try:
        sys.path[:0] = [str(ROOT / 'grpo_workstation_lab/adapters'), str(ROOT / 'benchmarks'), str(HERE), str(HERE.parent)]
        import torch
        import torch.distributed as dist
        from torch.distributed.fsdp import register_fsdp_forward_method, fully_shard
        torch.set_num_threads(4)
        torch.set_num_interop_threads(1)
        torch.cuda.set_device(rank)
        require(torch.cuda.device_count() == 6 and str(torch.cuda.get_device_properties(rank).uuid).lower().removeprefix('gpu-')
                == plan['GPU_UUIDs'][rank].lower().removeprefix('gpu-'), 'Physical rank UUID mapping')
        cap = plan['cost']['allocator_bytes'][str(rank)]
        torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(rank).total_memory, rank)
        torch.use_deterministic_algorithms(False, warn_only=False)
        matmul = torch.backends.cuda.matmul
        matmul.allow_tf32 = matmul.allow_bf16_reduced_precision_reduction = matmul.allow_fp16_reduced_precision_reduction = False
        dist.init_process_group('nccl', timeout=timedelta(seconds=120))
        require(dist.get_world_size() == 6 and dist.get_rank() == rank, 'Six-rank native FSDP group')
        import qat_bf16_recomputed_policy_v25 as factory
        import qat_bf16_recomputed_policy_v1 as original
        import qat_actor_native_marlin_linear_v4 as native
        import gemma_tiled_efficient_training_v8 as attention
        import qat_full_update as old
        import qat_actor_eager_native_norm_forward_v2 as original_norm
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        bootstrap = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-bootstrap-v1.py', 'group_bootstrap')
        cursor = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py', 'group_cursor')
        transport = load(HERE / 'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py', 'group_transport')
        decode = load(HERE / 'sft31_w4_input_vjp_v1.py', 'native_group_decode')
        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')
        scheduler = load(HERE / (PREFIX + 'fullmodel-v1.py'), 'grpo_native_group_autograd')
        norm_storage = load(HERE / 'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py', 'native_norm_storage')
        import resum_training as resum
        from transformers.models.gemma4 import modeling_gemma4 as gemma
        grouped_path = HERE / 'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
        grouped_namespace = dict(gemma.__dict__)
        exec(compile(grouped_path.read_text(), str(grouped_path), 'exec'), grouped_namespace)
        grouped_forward = grouped_namespace['forward']
        replicated_init = scheduler.ignored_init(original.init_policy, fully_shard, enabled=True)
        store = dist.distributed_c10d._get_default_store()
        startup_gate = cursor.CohortGate(dist.PrefixStore('startup/', store), rank,
                                       plan['root_admission']['attempt_id'])
        def mark(name):
            nonlocal phase
            phase = name
            row = dict(phase=name, elapsed_seconds=time.monotonic() - began,
                allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(), peak_reserved_bytes=torch.cuda.max_memory_reserved(),
                max_RSS_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
            phases.append(row)
            write(output / f'rank{rank}.phase{len(phases):02d}.json', row)
            require(row['peak_reserved_bytes'] <= cap, 'Historical allocator peak bound')
        def stage(name, action):
            mark(name + '_begin')
            result = error = None
            try:
                result = action()
            except BaseException as caught:
                error = caught
                cur = runtime.weights.cursor if runtime is not None else None
                write(output / f'rank{rank}.local-error-{name}.json', dict(rank=rank,
                    phase=name, type=type(caught).__name__, message=str(caught)[:8192],
                    traceback=traceback.format_exception(caught),
                    cursor=None if cur is None else dict(index=cur.index, window=cur.window,
                        stage=cur.stage, layers=cur.layers, events=cur.events[-16:], VJPs=cur.vjp_counts),
                    memory_stats=torch.cuda.memory_stats(), allocated_bytes=torch.cuda.memory_allocated(),
                    reserved_bytes=torch.cuda.memory_reserved(), elapsed_seconds=time.monotonic()-began))
            startup_gate(name, error)
            if error is not None:
                raise error
            mark(name + '_complete')
            return result
        def checkpoint_identity():
            record = plan['checkpoint_identity']; path = Path(record['path']); info = path.stat()
            require([info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns] == record['stat'], 'Original checkpoint stat')
            with path.open('rb') as file:
                count = struct.unpack('<Q', file.read(8))[0]
                require(0 < count <= 2**20, 'Bounded original header')
                require(hashlib.sha256(file.read(count)).hexdigest() == record['header_sha256'], 'Original checkpoint header')
        stage('checkpoint_header', checkpoint_identity)
        native.disable_native_marlin_cpu_mirror()
        base = Path(plan['checkpoint_identity']['path']).parent
        policy = stage('native_meta_factory', lambda: factory.make_policy(base))
        policy.train()
        policy.text_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        state = stage('original_raw_meta_binding', lambda: bootstrap.install_meta(policy, torch, native,
                    decode.decode_weight, torch.device('cuda', rank), enabled=True))
        # All410 native projections have been removed; every remaining head,
        # norm, LoRA and buffer is initialized by the unmodified original code.
        policy, mesh = stage('native_materialization_FSDP', lambda: replicated_init(policy, base))
        require(mesh.size() == 6 and factory.init_policy is original.init_policy
                and state.policy is policy and policy.lm_head.weight is policy.text_model.embed_tokens.weight,
                'Original initializer and tied-head policy identity')
        require(len([p for p in policy.parameters() if p.requires_grad]) == 220
                and all(not p.is_meta and p.dtype == torch.bfloat16 for p in policy.parameters()),
                'All original220 trainable BF16 objects materialized')
        # Execute the pinned native method; never assign any FSDP state fields.
        stage('native_root_lazy_init', policy._get_fsdp_state()._lazy_init)
        raw_group = stage('raw_NCCL_group', lambda: dist.new_group(ranks=list(range(6)), backend='nccl', timeout=timedelta(seconds=120)))
        runtime = stage('canonical_shards_and_group_transport', lambda: bootstrap.after_native_fsdp(state, dist,
            raw_group, store, plan['root_admission']['attempt_id'], cursor, transport,
            allocator_cap_bytes=cap, enabled=True))
        def diagnostic(_policy, callback, value):
            return callback(value)
        require(not hasattr(policy, '_group32k_operation'), 'Fresh native root operation method')
        policy._group32k_operation = MethodType(diagnostic, policy)
        register_fsdp_forward_method(policy, '_group32k_operation')
        owned_root_method = policy._group32k_operation
        fixture_path = Path(plan['inputs'])
        require(fixture_path.stat().st_size <= 4*2**20, 'Bounded real long SFT fixture')
        fixture = json.loads(fixture_path.read_text())
        require(fixture['model'] == '31b' and fixture['context_cap'] == 32768
                and fixture['global_target_tokens'] == 2027
                and [len(e['input_ids']) for e in fixture['examples']] == plan['operation']['actual_tokens'],
                'Exact natural long single-document batch and masked global denominator')
        example = fixture['examples'][rank]
        ids = torch.tensor(example['input_ids'], device='cuda', dtype=torch.long)
        target_positions = torch.arange(example['loss_start'], len(ids), device='cuda')
        masks = {'full_attention': attention.TrainingMask(len(ids), None), 'sliding_attention': attention.TrainingMask(len(ids), 1024)}
        selected = [p for _,p,_ in scheduler.trainable_rows(policy,torch)]
        parameter_names = [n for n,p,l in scheduler.trainable_rows(policy,torch)]
        initial_parameters = [p.detach().clone() for p in selected]
        optimizer = torch.optim.AdamW(selected, lr=1e-5)
        def adapter_digest():
            digest = hashlib.sha256()
            for parameter in selected:
                digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
            return digest.hexdigest()
        initial_digest = adapter_digest()
        mark('real_long_tokens_and_Adam_ready')
        unused_kv = load(HERE/'baseline32k-large-unused-kv-v1.py', 'private_unused_shared_KV')
        useful = load(HERE/'baseline32k-large-useful-work-v1.py', 'large_useful_matrix_work').report(policy,state.owner,len(ids),len(target_positions))
        from energy import BoardEnergy
        from training_state import export_training_state
        energy = BoardEnergy([plan['GPU_UUIDs'][rank]])
        pass_gate = cursor.CohortGate(dist.PrefixStore('sustained/',store),rank,plan['root_admission']['attempt_id'])
        rows = []
        loop_start = loop_stop = None
        def objective(_value):
            states = policy.text_model(input_ids=ids.unsqueeze(0), attention_mask=masks, use_cache=False).last_hidden_state[0]
            logprobs = resum.selected_logprobs(states, policy.lm_head, ids, target_positions,
                chunk_size=128, softcap=policy.text_model.config.final_logit_softcapping)
            return -logprobs.sum() * 6 / fixture['global_target_tokens']
        with unused_kv.binding(policy, enabled=True), norm_storage.binding(policy, torch, original_norm, enabled=True), \
                attention_binding(torch, attention, ALL_ATTENTION_FUNCTIONS, candidate) as (core,calls):
            for repetition in range(1000):
                if repetition == 1:
                    with torch.no_grad():
                        for parameter,initial in zip(selected,initial_parameters):
                            parameter.copy_(initial)
                    optimizer = torch.optim.AdamW(selected,lr=1e-5)
                    require(adapter_digest()==initial_digest,'Restore original adapters before measured trajectory')
                    torch.cuda.empty_cache()
                optimizer.zero_grad(set_to_none=True)
                policy.zero_grad(set_to_none=True)
                runtime.weights = scheduler.new_pass(cursor,runtime.transport,pass_gate,enabled=True)
                raw_start = len(runtime.transport.collectives)
                call_start = dict(calls['backward'])
                dist.barrier(); torch.cuda.synchronize()
                if repetition == 1:
                    control = output/'pm_sync'
                    token = read(control/'config.json')['token']
                    write(control/f'rank{rank}.ready.json',dict(token=token,rank=rank,pid=os.getpid()))
                    deadline = time.monotonic()+60
                    while not (control/'release.json').exists():
                        require(time.monotonic()<deadline,'Collector setup60s bound')
                        time.sleep(.05)
                    require(read(control/'release.json')==dict(token=token,status='ready'),'Exact collector release token')
                    dist.barrier(); torch.cuda.synchronize()
                start = energy.snapshot()
                started_utc = datetime.now(timezone.utc).isoformat()
                if repetition == 1:
                    loop_start = start
                phases_now = {}
                with scheduler.scope(policy,torch,grouped_forward,state.function,runtime.transport,runtime.weights,enabled=True) as checkpoint:
                    began_forward = time.monotonic()
                    loss = stage('real_native_SFT_loss',lambda:policy._group32k_operation(objective,None))
                    require(bool(torch.isfinite(loss)),'Finite original masked loss')
                    torch.cuda.synchronize()
                    phases_now['forward_seconds'] = time.monotonic()-began_forward
                    began_backward = time.monotonic()
                    stage('real_native_SFT_backward',loss.backward)
                    torch.cuda.synchronize()
                    phases_now['backward_seconds'] = time.monotonic()-began_backward
                    completion = checkpoint.complete(backward=True)
                require(len(runtime.transport.collectives)-raw_start==120
                    and {kind:calls['backward'][kind]-call_start[kind] for kind in ('local','global')}=={'local':50,'global':10},
                    'Every real update has all60 native VJPs and120 raw gathers')
                began_sync = time.monotonic()
                sync = stage('direct_GPU_gradient_AVG',lambda:scheduler.mean_allreduce(torch,dist,policy,enabled=True))
                phases_now['gradient_sync_seconds'] = time.monotonic()-began_sync
                began_validation = time.monotonic()
                norm_squared = torch.zeros((),device='cuda',dtype=torch.float32)
                nonzero_a = 0
                for name,parameter in zip(parameter_names,selected):
                    require(parameter.grad is not None and bool(torch.isfinite(parameter.grad).all()),'Finite actual reduced gradient')
                    if 'lora_A' in name and bool(parameter.grad.ne(0).any()):
                        nonzero_a += 1
                    if rank == 0:
                        norm_squared.add_(parameter.grad.float().square().sum())
                norm_tensor = norm_squared.sqrt(); dist.broadcast(norm_tensor,src=0)
                norm = float(norm_tensor)
                require(0<norm<float('inf') and (repetition<2 or nonzero_a>0),'Finite nonzero continuous original LoRA gradients')
                with torch.no_grad():
                    for parameter in selected:
                        parameter.grad.mul_(min(1.0,1.0/norm))
                phases_now['gradient_validation_clip_seconds'] = time.monotonic()-began_validation
                began_optimizer = time.monotonic()
                stage('real_Adam_update',optimizer.step)
                torch.cuda.synchronize()
                require(all(int(optimizer.state[p]['step'])==max(1,repetition) for p in selected),'All220 matching genuine Adam counters')
                phases_now['optimizer_seconds'] = time.monotonic()-began_optimizer
                began_wait = time.monotonic()
                dist.barrier(); torch.cuda.synchronize()
                phases_now['final_sync_wait_seconds'] = time.monotonic()-began_wait
                stop = energy.snapshot(); loop_stop = stop
                row = dict(repetition=repetition,warmup=repetition==0,optimizer_step=max(1,repetition),
                    start_monotonic_seconds=start['monotonic_seconds'],stop_monotonic_seconds=stop['monotonic_seconds'],
                    started_utc=started_utc,ended_utc=datetime.now(timezone.utc).isoformat(),
                    step_seconds=stop['monotonic_seconds']-start['monotonic_seconds'],
                    adapter_grad_norm=norm,nonzero_lora_a_gradient_count=nonzero_a,
                    input_tokens=len(ids),target_tokens=len(target_positions),
                    global_loss_contribution=float(loss.detach())/6,energy=energy.interval(start,stop),
                    raw_gathers=120,completion=completion,gradient_sync=sync,**phases_now)
                rows.append(row)
                (output/f'rank{rank}.json').write_text(json.dumps(dict(rank=rank,rows=rows),indent=2,allow_nan=False)+'\n')
                del loss
                if repetition>0:
                    finished = torch.tensor(int(rank==0 and repetition>=2 and stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600),device='cuda',dtype=torch.int32)
                    dist.broadcast(finished,src=0)
                    if int(finished):
                        break
        require(loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds')
        require(all(bool(torch.isfinite(p).all()) and all(bool(torch.isfinite(optimizer.state[p][key]).all()) for key in ('exp_avg','exp_avg_sq')) for p in selected),'Finite final adapter and Adam values')
        result = dict(rank=rank,rows=rows,arithmetic=useful,updates=repetition,
            measured_loop=energy.interval(loop_start,loop_stop),
            attention_calls=calls,raw_gathers=len(runtime.transport.collectives),
            actual_input_tokens=len(ids),supervised_tokens=len(target_positions),
            optimizer_steps=repetition,complete_cycles=0,full_training_fit=True,
            numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False,
            scope='Sustained natural-long masked SFT; separate reset warmup then continuous Adam; resident original raw shards and compact grouped checkpoints. FP32 common norm; no quality claim.')
        per_rank = [None]*6
        dist.all_gather_object(per_rank,result)
        if rank==0:
            start_time = min(r['rows'][1]['start_monotonic_seconds'] for r in per_rank)
            stop_time = max(r['rows'][-1]['stop_monotonic_seconds'] for r in per_rank)
            write(output/'result.json',dict(model='31b',inputs_sha256=sha(fixture_path),activation_storage='gpu',trajectory=True,
                uuids=plan['GPU_UUIDs'],per_rank=per_rank,
                measured_loop=dict(updates=repetition,seconds=stop_time-start_time,joules=sum(r['measured_loop']['joules'] for r in per_rank)),
                counter_period_ns=20000000,numerical_qualified=False,pilot_quality_qualified=False,broader_quality_qualified=False))
        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)
        final_digest = adapter_digest()
        digests = [None]*6
        dist.all_gather_object(digests, final_digest)
        require(final_digest != initial_digest and len(set(digests)) == 1,
                'Actual changed adapters and same optimizer result on all6 ranks')
        result.update(original_adapter_sha256=initial_digest,postupdate_adapter_sha256=final_digest)
        require(policy._group32k_operation is owned_root_method, 'Owned native root forward method')
        del policy._group32k_operation
        old.assert_frozen_base(policy)
        stage('final_native_drain', runtime.drain.drain_FSDP)
        require(not runtime.transport.rows and runtime.weights.cursor.index == 30
                and all(slot['state'] == 'RETIRED' for slot in runtime.transport.buffers), 'All group raw storage retired')
        state.owner.close()
        runtime.transport.buffers.clear(); runtime.transport.canonical.clear(); state.canonical.clear()
        # Fit retains hashes and actual Adam counters; no checkpoint payload exports.
        stage('raw_process_group_cleanup', lambda: dist.destroy_process_group(raw_group))
        mark('operation_complete')
        result.update(rank=rank, phases=phases, allocator='default', policy_source='original_factory25_initializer_v1_public_ignored_LoRA_seam',
            original_canonical_bytes=2745630720, four_raw_slot_bytes=1139539968,
            all220_LoRA_gradients=True, hidden_input_gradient=False, complete_group_autograd=True,
            fullpolicy_qualified=False, actor_policy_equivalence_qualified=False,
            elapsed_seconds=time.monotonic() - began, cleanup_complete=True,
            source_scope='Actual native original materialization/FSDP with real natural-long inputIDs/masked loss/Adam1')
        write(output / f'rank{rank}.result.json', result)
        dist.destroy_process_group()
        signal.alarm(0)
    except BaseException as error:
        if runtime is not None:
            runtime.transport.retain_after_failure(error)
        write(output / f'rank{rank}.failure.json', dict(rank=rank, phase=phase,
            type=type(error).__name__, message=str(error)[:4096], phases=phases,
            elapsed_seconds=time.monotonic() - began, passed=False, retained_until_process_teardown=True))
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', action='store_true'); parser.add_argument('--plan', type=Path)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if not args.run:
        print('{"default_off":true,"framework_imports":0,"GPU_calls":0}'); return
    require(args.output is not None, 'Actual root-owned operation output')
    run(admission(args.plan), args.output.resolve())


if __name__ == '__main__':
    main()
