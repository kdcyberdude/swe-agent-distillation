"""Compare native/ joined-pack256 VJPs at one retained adapter checkpoint.

One forward/backward per six-rank process, with native forward in both arms.
No clipping, Adam update, held-out scoring or measured-throughput claim.
"""
import ast
import hashlib
import inspect
from pathlib import Path
from types import SimpleNamespace

try:
    from . import large_sft_gradient_diagnostic as diagnostic
    from . import large_sft_run as base
except ImportError:
    import large_sft_gradient_diagnostic as diagnostic
    import large_sft_run as base

CAPTURE_POINTS = [[2,59], [3,10], [4,10], [5,7]]


def render_run(source):
    source = diagnostic.render_warmup_run(source)
    replace = diagnostic.replace_once
    source = replace(source, '        initial_parameters = [p.detach().clone() for p in selected]',
                     '        _diagnostic.restore(locals())\n        initial_parameters = [p.detach().clone() for p in selected]')
    source = replace(source, '                began_sync = time.monotonic()',
                     "                _diagnostic.gradients(locals(), 'local')\n                began_sync = time.monotonic()")
    before = '''                with torch.no_grad():
                    for parameter in selected:
                        parameter.grad.mul_(min(1.0,1.0/norm))
                phases_now['gradient_validation_clip_seconds'] = time.monotonic()-began_validation
                began_optimizer = time.monotonic()
                stage('real_Adam_update',optimizer.step)
                torch.cuda.synchronize()
                require(all(int(optimizer.state[p]['step'])==max(1,repetition) for p in selected),'All220 matching genuine Adam counters')
                phases_now['optimizer_seconds'] = time.monotonic()-began_optimizer'''
    after = '''                _diagnostic.gradients(locals(), 'reduced')
                require(not optimizer.state, 'Diagnostic must not create Adam state')
                phases_now['gradient_validation_clip_seconds'] = time.monotonic()-began_validation
                phases_now['optimizer_seconds'] = 0.0'''
    source = replace(source, before, after)
    source = replace(source, 'optimizer_step=max(1,repetition),', 'optimizer_step=0,')
    source = replace(source, '        _diagnostic.completed(rows[0], initial_digest)',
                     '        _diagnostic.completed(rows[0], adapter_digest())')
    source = replace(source, '            optimizer_steps=1, original_adapter_sha256=initial_digest,',
                     '            optimizer_steps=0, original_adapter_sha256=initial_digest,')
    source = replace(source, "schema='large_sft_gradient_warmup_diagnostic_v1'",
                     "schema='large_sft_same_state_gradient_diagnostic_v1'")
    source = replace(source, "            scope='One genuine warmup update only; no measured trajectory or quality export')",
                     "            scope='One fixed-checkpoint forward/backward; zero clipping or optimizer updates')")
    source = replace(source, '    witness = rank_leases(output, plan)',
                     '    witness = _check_rank_lease(output, plan)')
    source = replace(source, "        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')",
                     '        candidate = _attention_provider')
    ast.parse(source)
    return source


class Capture(diagnostic.Capture):
    def __init__(self, output, rank, plan):
        super().__init__(output, rank, plan['diagnostic_initial_adapter_sha256'],
                         plan['source_sha256'], maximum_bytes=12*2**30)
        self.restart = plan['diagnostic_restart']
        self.seed = plan['diagnostic_seed']
        self.layers = {layer for gpu,layer in plan.get('diagnostic_attention_captures', []) if gpu == rank}
        self.saved = {}

    def initial(self, namespace):
        self.torch = namespace['torch']
        self.torch.manual_seed(self.seed)
        self.rng_before = self.rng_hashes()
        super().initial(namespace)

    def rng_hashes(self):
        return dict(CPU=hashlib.sha256(self.torch.get_rng_state().numpy().tobytes()).hexdigest(),
                    CUDA=hashlib.sha256(self.torch.cuda.get_rng_state().cpu().numpy().tobytes()).hexdigest())

    def capture(self, layer, q, k, v, incoming, window):
        if not self.initial_verified:
            raise ValueError('Initial checkpoint identity required before attention capture')
        if layer not in self.layers or layer in self.captured:
            return
        from safetensors.torch import save_file
        tensors = dict(Q=q, K=k, V=v, gO=incoming)
        wanted = sum(value.numel()*value.element_size() for value in tensors.values())
        if self.bytes+wanted > self.maximum_bytes:
            raise MemoryError('Bounded attention and gradient capture budget')
        manifest = dict(rank=self.rank, layer=layer, window=window, scale=1.0, dropout=0.0,
            stage='Immediately before actual same-state core.vjp',
            initial_adapter_sha256=self.expected, source_sha256=self.sources, tensors={})
        for name,value in tensors.items():
            path = self.output/f'rank{self.rank}.layer{layer}.{name}.safetensors'
            if path.exists():
                raise ValueError('Preserve previous attention capture')
            cpu = value.detach().cpu().contiguous()
            save_file({name:cpu}, str(path))
            del cpu
            manifest['tensors'][name] = dict(path=str(path), sha256=base.sha(path),
                shape=list(value.shape), stride=list(value.stride()), dtype=str(value.dtype),
                logical_bytes=value.numel()*value.element_size())
        self.write(f'rank{self.rank}.layer{layer}.manifest.json', manifest)
        self.bytes += wanted
        self.captured.add(layer)

    def restore(self, namespace):
        from safetensors import safe_open
        torch = namespace['torch']
        metadata = base.read(self.restart['metadata'])
        names, selected = namespace['parameter_names'], namespace['selected']
        if metadata['parameter_names'] != names or len(names) != 220:
            raise ValueError('Exact retained 220 adapter identities required')
        with safe_open(self.restart['payload'], framework='pt', device='cpu') as checkpoint:
            with torch.no_grad():
                for index, parameter in enumerate(selected):
                    key = f'parameter_{index}'
                    value = checkpoint.get_tensor(key)
                    record = metadata['tensors'][key]
                    if (record['distributed'] or value.shape != parameter.shape
                        or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all())):
                        raise ValueError('Exact finite unsharded adapter shape and dtype required')
                    parameter.copy_(value)

    def gradients(self, namespace, stage):
        if not self.initial_verified or stage not in ('local', 'reduced') or stage in self.saved:
            raise ValueError('Unique gradient capture after checkpoint identity required')
        if stage == 'reduced' and self.rank != 0:
            return
        from safetensors.torch import save_file
        torch = namespace['torch']
        values = {}
        for name, parameter in zip(namespace['parameter_names'], namespace['selected']):
            if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                raise ValueError('All 220 finite actual gradients required')
            values[name] = parameter.grad.detach().cpu().contiguous().clone()
        wanted = sum(value.numel()*value.element_size() for value in values.values())
        if self.bytes + wanted > self.maximum_bytes:
            raise MemoryError('Bounded gradient payload')
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output/f'rank{self.rank}.{stage}-gradients.safetensors'
        if path.exists():
            raise ValueError('Preserve previous gradient payload')
        save_file(values, str(path))
        self.bytes += wanted
        self.saved[stage] = dict(path=str(path), sha256=base.sha(path),
                                 logical_bytes=wanted, parameter_count=len(values))

    def completed(self, row, final_digest):
        expected = {'local', 'reduced'} if self.rank == 0 else {'local'}
        rng_after = self.rng_hashes()
        if (not self.initial_verified or final_digest != self.expected
            or set(self.saved) != expected or self.captured != self.layers
            or row['optimizer_step'] != 0 or rng_after != self.rng_before):
            raise ValueError('Unchanged checkpoint and all declared gradient captures required')
        self.write(f'rank{self.rank}.diagnostic-summary.json', dict(
            rank=self.rank, diagnostic_complete=True, optimizer_steps=0,
            measured_updates=0, initial_adapter_sha256=self.expected,
            final_adapter_sha256=final_digest, row=row, gradients=self.saved,
            seed=self.seed, rng_before=self.rng_before, rng_after=rng_after, rng_unchanged=True,
            captured_layers=sorted(self.captured), captured_logical_bytes=self.bytes,
            numerical_qualified=False, training_quality_qualified=False))


def validate_plan(plan):
    if (plan['mode'] != 'same_state_diagnostic' or plan['attention'] not in ('native', 'joined_pack256')
        or plan['updates'] != 1 or plan['measured_updates'] != 0
        or type(plan.get('diagnostic_seed')) is not int or plan['diagnostic_seed'] != 7
        or plan.get('diagnostic_attention_captures') != CAPTURE_POINTS
        or not plan['root_admission'].get('attempt_id')
        or not plan['root_admission'].get('admitted')
        or plan['cost']['worker_seconds'] > 450 or plan['cost']['controller_seconds'] > 480
        or set(plan['cost']['allocator_bytes'].values()) != {22*2**30}):
        raise ValueError('Exact bounded same-state diagnostic plan required')
    base.validate_plan(dict(plan, mode='pilot', attention='native'))
    restart = plan['diagnostic_restart']
    for name in ('metadata', 'payload'):
        path = restart[name]
        if plan['source_sha256'].get(path) != restart[name+'_sha256'] or base.sha(path) != restart[name+'_sha256']:
            raise ValueError('Retained checkpoint must be current and source-pinned')
    if restart['adapter_sha256'] != plan['diagnostic_initial_adapter_sha256']:
        raise ValueError('Common retained adapter digest required')
    return plan


def provider(arm):
    native = base.load(base.RESEARCH/'baseline32k-large-natural-attention-v1.py', 'same_state_native_attention')
    if arm == 'native':
        return native
    if arm != 'joined_pack256':
        raise ValueError('Unknown backward arm')
    backward = base.load(base.HERE/'large_sft_joined_pack256_attention.py', 'same_state_joined_attention')
    def create(torch, *, enabled=False):
        core = native.create(torch, enabled=enabled)
        candidate = backward.create(torch, enabled=enabled)
        core.vjp = candidate.vjp
        core.same_state_backward_ledger = candidate.ledger
        return core
    return SimpleNamespace(create=create, LENGTHS=native.LENGTHS)


def rank_main(plan, output):
    import os
    native = base.load(base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'same_state_original_native')
    capture = Capture(output/'diagnostics', int(os.environ['LOCAL_RANK']), plan)
    binding = diagnostic.private_function(diagnostic.render_binding(inspect.getsource(native.attention_binding)),
        {**native.__dict__, '_diagnostic':capture}, 'attention_binding', str(__file__)+':binding')
    function = diagnostic.private_function(render_run(inspect.getsource(native.run)),
        {**native.__dict__, 'attention_binding':binding, '_diagnostic':capture, '_check_rank_lease':base.check_rank_lease,
         '_attention_provider':provider(plan['attention'])}, 'run', str(__file__)+':run')
    function(plan, output)


def render_controller(source):
    source = diagnostic.render_controller(source)
    source = diagnostic.replace_once(source, 'r["optimizer_steps"] == 1', 'r["optimizer_steps"] == 0')
    return diagnostic.replace_once(source, 'warmup_optimizer_updates=1,', 'warmup_optimizer_updates=0,')


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rank', action='store_true')
    args = parser.parse_args()
    if args.rank:
        rank_main(validate_plan(base.read(args.plan)), args.output)
    else:
        function = diagnostic.private_function(render_controller(inspect.getsource(base.controller)),
            {**base.__dict__, 'validate_plan':validate_plan, 'ENTRY':Path(__file__).resolve()},
            'controller', str(__file__)+':controller')
        function(args.plan.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
