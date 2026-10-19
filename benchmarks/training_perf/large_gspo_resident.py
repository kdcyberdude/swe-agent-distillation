"""GSPO composition of the retained large-SFT raw-weight schedule.

Frozen packed forwards and BF16 input VJPs stay native. Canonical W4 shards
remain on GPUs, while four-layer checkpoints bound live weight windows. The
220 LoRA tensors stay replicated and receive the native per-response six-rank
gradient average before accumulating the two responses.
Sampled cycles require matched numerical admission and native actor controls.
"""
import ast
from contextlib import contextmanager, nullcontext
from datetime import timedelta
import importlib.util
import hashlib
import inspect
import json
import linecache
import os
from pathlib import Path
import time
from types import MethodType, SimpleNamespace

ROOT = Path(os.environ.get('RL_BASELINE_REPO_ROOT', Path(__file__).resolve().parents[2]))
RESEARCH = ROOT / 'benchmarks/training_perf/research'
FILES = {
    'bootstrap': 'sft31-32k-context-resume-20261011-grouped-owner-bootstrap-v1.py',
    'cursor': 'sft31-32k-context-resume-20261011-grouped-owner-cursor-v1.py',
    'transport': 'sft31-32k-context-resume-20261011-grouped-owner-transport-v1.py',
    'decode': 'sft31_w4_input_vjp_v1.py',
    'scheduler': 'grpo-fullcycle-large-default-20261011-fullmodel-v1.py',
    'norms': 'grpo-fullcycle-root-default-20261011-norm-retirement-v1.py',
    'unused': 'baseline32k-large-unused-kv-v1.py',
}


def load(name):
    path = RESEARCH / FILES[name]
    spec = importlib.util.spec_from_file_location('gspo_resident_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def source_files():
    return [RESEARCH / name for name in [*FILES.values(),
        'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py',
        'sft31-current-packed-frozen-owner-resume-20261009-owner-v1.py',
        'sft31-current-P2P-layer-sharded-owner-resume-20261010-candidate-v1.py',
        'sft31-current-P2P-layer-sharded-owner-resume-20261010-training-binding-v1.py']] + [
            RESEARCH.parent / 'large_sft_activation_storage.py']


def require_admission(path):
    proof = json.loads(Path(path).read_text())
    rows = proof.get('parameters', [])
    if (not proof.get('passed') or len(rows) != 220 or len({r.get('name') for r in rows}) != 220
            or proof.get('scope') != 'Matched first-update adapter and Adam moments'
            or any(set(row.get('adam', {})) != {'exp_avg', 'exp_avg_sq'} for row in rows)
            or any(not metric.get('passed') or metric.get('relative_l2_limit') != .02
                for row in rows for metric in [row['adapter'], *row['adam'].values()])):
        raise ValueError('Passed matched220-tensor adapter/Adam numerical admission required')
    return proof


def require_configuration(proof, plan, manifest=None):
    if proof['candidate_configuration'] != {k: plan[k] for k in ('learner_attention', 'resident_learner', 'reuse_mlp')}:
        raise ValueError('Resident configuration differs from its matched numerical admission')
    sources = {Path(path).name: digest for path, digest in plan['sources'].items()}
    if any(sources.get(name) != digest for name, digest in proof['candidate_source_sha256'].items()):
        raise ValueError('Resident runtime source differs from its matched numerical admission')
    for path, digest in proof['candidate_dependency_sha256'].items():
        if manifest is None:
            with Path(path).open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        else:
            actual = manifest['source_sha256'].get(path)
        if actual != digest:
            raise ValueError('Resident dependency differs from numerical admission: '+path)


def initialize(torch, factory, policy, base, plan, audit):
    if plan.get('replay_groups'):
        if plan['mode'] != 'pilot' or plan.get('qat_actor_inference'):
            raise ValueError('Resident retained-group replay requires pilot mode without generation')
    elif not (plan.get('resident_admission_file') and len(plan.get('native_actor_controls', [])) == 6
              and plan.get('qat_actor_inference')):
        raise ValueError('Resident generation requires retained-group numerical admission and native actor controls')
    else:
        require_configuration(require_admission(plan['resident_admission_file']), plan)
    import torch.distributed as dist
    from torch.distributed.fsdp import fully_shard
    import qat_bf16_recomputed_policy_v1 as original
    import qat_actor_native_marlin_linear_v4 as native
    from transformers.models.gemma4 import modeling_gemma4 as gemma
    modules = {name: load(name) for name in FILES}
    # Load the existing pure source transformer without importing its unrelated
    # SFT runner chain. Offload only group boundaries; inner replay stays GPU.
    path = RESEARCH.parent / 'large_sft_activation_storage.py'
    source = path.read_text()
    for name, target in [('offload_scheduler', 'scheduler'), ('expand_transport_bound', 'transport')]:
        function, = [node for node in ast.parse(source).body
                     if isinstance(node, ast.FunctionDef) and node.name == name]
        namespace = dict(inspect=inspect, linecache=linecache, __file__=str(path))
        exec(compile(ast.get_source_segment(source, function), str(path), 'exec'), namespace)
        modules[target] = namespace[name](modules[target])
    cap = (28 if torch.cuda.get_device_capability(0) == (12, 0) else 22) * 2**30
    torch.cuda.set_per_process_memory_fraction(cap / torch.cuda.get_device_properties(0).total_memory, 0)
    native.disable_native_marlin_cpu_mirror()
    state = modules['bootstrap'].install_meta(policy, torch, native, modules['decode'].decode_weight,
        torch.device('cuda', 0), enabled=True)
    if factory.init_policy is not original.init_policy:
        raise ValueError('Retained native initializer required')
    initializer = modules['scheduler'].ignored_init(original.init_policy, fully_shard, enabled=True)
    policy, mesh = initializer(policy, base)
    policy._get_fsdp_state()._lazy_init()
    raw = dist.new_group(ranks=list(range(6)), backend='nccl', timeout=timedelta(seconds=120))
    store = dist.PrefixStore('gspo-resident/', dist.distributed_c10d._get_default_store())
    runtime = modules['bootstrap'].after_native_fsdp(state, dist, raw, store,
        plan['resident_attempt'], modules['cursor'], modules['transport'], allocator_cap_bytes=cap, enabled=True)
    path = RESEARCH / 'sft31-32k-context-resume-20261011-grouped-native-forward-v1.py'
    namespace = dict(vars(gemma))
    exec(compile(path.read_text(), str(path), 'exec'), namespace)
    gate = modules['cursor'].CohortGate(dist.PrefixStore('passes/', store), dist.get_rank(), plan['resident_attempt'])
    policy._gspo_resident = SimpleNamespace(modules=modules, state=state, runtime=runtime,
        grouped_forward=namespace['forward'], gate=gate, host_canonical=None,
        transport_class=type(runtime.transport), raw_group=raw, layout=runtime.transport.layout,
        drain=runtime.transport.drain_fsdp, cap=cap)

    def forward(self, ids, cache=None, generate=False):
        if cache is not None or generate:
            raise ValueError('Resident replay accepts a complete learner response only')
        import gemma_tiled_efficient_training_v8 as attention
        masks = {'full_attention': attention.TrainingMask(ids.shape[-1], None),
                 'sliding_attention': attention.TrainingMask(ids.shape[-1], 1024)}
        return self.text_model(input_ids=ids, attention_mask=masks, use_cache=False).last_hidden_state
    policy.forward = MethodType(forward, policy)
    audit['resident_learner'] = dict(canonical_bytes=modules['transport'].LOCAL_BYTES,
        allocator_cap_bytes=cap, raw_window_bytes=sum(runtime.transport.capacities),
        replicated_trainable_elements=43827200, generation_qualified=False,
        saved_tensors='Only group boundaries on CPU; native inner replay on GPU')
    # The unchanged actor owns ordinary prepared CPU weights between learner
    # calls. Raw-owner staging is bound only inside each complete learner pass.
    native._native_prepared = state.owner.original_prepared
    native._CPU_PREPARED_MIRROR_ENABLED = True
    return policy, mesh


def before_generation(plan, policy, torch, audit):
    if not plan.get('resident_learner') or not plan.get('qat_actor_inference'):
        return
    binding = policy._gspo_resident
    transport = binding.runtime.transport
    if (transport.failed or transport.rows or transport.replacement is not None
            or any(slot['state'] != 'RETIRED' for slot in transport.buffers)):
        raise ValueError('Raw-weight phase may retire only a quiescent successful transport')
    start = time.monotonic()
    allocated = torch.cuda.memory_allocated()
    identity = binding.modules['transport'].identity
    if binding.host_canonical is None:
        binding.host_canonical = {layer: value.cpu() for layer, (value, _) in transport.canonical.items()}
        binding.host_stamps = {layer: identity(value) for layer, value in binding.host_canonical.items()}
    binding.state.canonical.clear()
    binding.runtime.weights = binding.runtime.transport = None
    # End this quiescent transport's lifetime explicitly. Old completed
    # autograd class cycles must not keep raw allocations in the actor budget.
    transport.canonical.clear()
    transport.buffers.clear()
    del transport
    torch.cuda.empty_cache()
    audit.setdefault('resident_weight_phases', []).append(dict(phase='retire_GPU_raw_before_generation',
        seconds=time.monotonic()-start, released_allocated_bytes=allocated-torch.cuda.memory_allocated(),
        preserved_CPU_bytes=sum(t.numel()*t.element_size() for t in binding.host_canonical.values()),
        useful_extra_flops=0))


def restore_transport(binding, torch, dist, audit):
    start = time.monotonic()
    identity = binding.modules['transport'].identity
    for layer, host in binding.host_canonical.items():
        if identity(host) != binding.host_stamps[layer]:
            raise ValueError('Canonical host weight bytes or lifetime changed between phases')
        value = host.to(binding.state.owner.device)
        binding.state.canonical[layer] = value, identity(value)
    binding.runtime.transport = binding.transport_class(torch, dist, binding.state.owner, binding.layout,
        binding.state.canonical, binding.raw_group, binding.drain, allocator_cap_bytes=binding.cap, enabled=True)
    audit.setdefault('resident_weight_phases', []).append(dict(phase='restore_GPU_raw_before_learner',
        seconds=time.monotonic()-start, useful_extra_flops=0))


@contextmanager
def scope(plan, policy, torch, audit):
    if not plan.get('resident_learner'):
        yield
        return
    import qat_actor_eager_native_norm_forward_v2 as original_norm
    import qat_actor_native_marlin_linear_v4 as native
    import torch.distributed as dist
    binding = policy._gspo_resident
    modules, runtime = binding.modules, binding.runtime
    previous = [(p, p.grad) for p in policy.parameters() if p.requires_grad]
    for parameter, _ in previous:
        parameter.grad = None
    if native._CPU_CACHE or native._GPU_CACHE:
        raise ValueError('Generation caches must retire before resident learner entry')
    previous_prepared, previous_mirror = native._native_prepared, native._CPU_PREPARED_MIRROR_ENABLED
    native._native_prepared = binding.state.owner.prepared
    native._CPU_PREPARED_MIRROR_ENABLED = False
    if runtime.transport is None:
        restore_transport(binding, torch, dist, audit)
    runtime.weights = modules['scheduler'].new_pass(modules['cursor'], runtime.transport, binding.gate, enabled=True)
    before = len(runtime.transport.collectives)
    with modules['unused'].binding(policy, enabled=True), \
            modules['norms'].binding(policy, torch, original_norm, enabled=True), \
            modules['scheduler'].scope(policy, torch, binding.grouped_forward, binding.state.function,
                runtime.transport, runtime.weights, enabled=True) as checkpoint:
        yield
        receipt = checkpoint.complete(backward=True)
    if len(runtime.transport.collectives) - before != 120:
        raise ValueError('Every complete response requires120 original raw gathers')
    if native._native_prepared != binding.state.owner.prepared or native._CPU_CACHE or native._GPU_CACHE:
        raise ValueError('Resident raw-weight and prepared-cache ownership changed')
    native._native_prepared, native._CPU_PREPARED_MIRROR_ENABLED = previous_prepared, previous_mirror
    audit.setdefault('resident_passes', []).append(receipt)
    audit.setdefault('resident_raw_collectives', []).append(runtime.transport.collectives[before:])
    reduce_response(binding, policy, torch, dist, previous, audit)


def reduce_response(binding, policy, torch, dist, previous, audit):
    receipt = binding.modules['scheduler'].mean_allreduce(torch, dist, policy, enabled=True)
    with torch.no_grad():
        for parameter, gradient in previous:
            if gradient is not None:
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad.add_(gradient)
    # Local loss already divides by G2. Keep FSDP's per-response reduction
    # followed by BF16 accumulation, including naturally cancelling gradients.
    receipt.update(loss_world_size_scale=1, response_reduction='AVG before response accumulation',
        objective='mean of twelve complete-response GSPO losses')
    audit.setdefault('resident_reductions', []).append(receipt)


def reduce(plan, policy, torch, dist, audit):
    if plan.get('resident_learner'):
        count = len(audit.get('resident_reductions', []))
        if count < 2 or count % 2:
            raise ValueError('Every resident update requires two independently reduced responses')


def saved_tensors(plan, torch, native_attention):
    return nullcontext() if plan.get('resident_learner') else native_attention.cpu_saved_tensors(torch)
