"""One real update and native held-out evaluation from common Adam step three."""
import argparse
import ast
import hashlib
import inspect
import os
from pathlib import Path
import uuid

try:
    from . import large_sft_same_state_diagnostic as fixed
    from . import large_sft_quality as quality
except ImportError:
    import large_sft_same_state_diagnostic as fixed
    import large_sft_quality as quality

base, diagnostic = fixed.base, fixed.diagnostic


class Continuation(fixed.Capture):
    def restore(self, namespace):
        super().restore(namespace)
        from safetensors import safe_open
        torch, optimizer = namespace['torch'], namespace['optimizer']
        if optimizer.state:
            raise ValueError('Fresh optimizer required for exact continuation restore')
        metadata = base.read(self.restart['metadata'])
        expected, actual = hashlib.sha256(), hashlib.sha256()
        with safe_open(self.restart['payload'], framework='pt', device='cpu') as checkpoint:
            for index, parameter in enumerate(namespace['selected']):
                restored = {}
                for key in ('step','exp_avg','exp_avg_sq'):
                    name = f'optimizer_{index}_{key}'
                    value, record = checkpoint.get_tensor(name), metadata['tensors'][name]
                    if (record['distributed'] or not bool(torch.isfinite(value).all())
                        or (key == 'step' and (value.shape != torch.Size([]) or value.dtype != torch.float32 or int(value) != 3))
                        or (key != 'step' and (value.shape != parameter.shape or value.dtype != parameter.dtype))):
                        raise ValueError('Exact finite step-three BF16 Adam state required')
                    restored[key] = value.clone() if key == 'step' else value.to(parameter.device).clone()
                    expected.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
                    actual.update(restored[key].detach().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
                optimizer.state[parameter] = restored
        self.optimizer_sha256 = actual.hexdigest()
        if self.optimizer_sha256 != expected.hexdigest():
            raise ValueError('Restored Adam bytes differ from common checkpoint')

    def completed(self, namespace):
        row, optimizer = namespace['rows'][0], namespace['optimizer']
        after = self.rng_hashes()
        steps = [int(optimizer.state[p]['step']) for p in namespace['selected']]
        if (not self.initial_verified or after != self.rng_before or row['warmup']
            or row['optimizer_step'] != 4 or steps != [4]*220
            or namespace['final_digest'] == self.expected):
            raise ValueError('One genuine unchanged-RNG continuation update required')
        self.write(f'rank{self.rank}.continuation-summary.json', dict(
            rank=self.rank, continuation_complete=True, continuation_updates=1,
            initial_adapter_sha256=self.expected, final_adapter_sha256=namespace['final_digest'],
            restored_optimizer_sha256=self.optimizer_sha256, initial_optimizer_step=3,
            final_optimizer_steps=steps, seed=self.seed, rng_before=self.rng_before,
            rng_after=after, rng_unchanged=True, row=row,
            numerical_qualified=False, training_quality_qualified=False))


def render_run(source):
    replace = diagnostic.replace_once
    source = replace(source, '            for repetition in range(1000):', '            for repetition in range(1):')
    source = replace(source,
        '        initial_parameters = [p.detach().clone() for p in selected]\n        optimizer = torch.optim.AdamW(selected, lr=1e-5)',
        '        optimizer = torch.optim.AdamW(selected, lr=1e-5)\n        _continuation.restore(locals())\n        initial_parameters = [p.detach().clone() for p in selected]')
    source = replace(source, '        initial_digest = adapter_digest()\n',
        '        initial_digest = adapter_digest()\n        _continuation.initial(locals())\n')
    source = replace(source, "int(optimizer.state[p]['step'])==max(1,repetition)", "int(optimizer.state[p]['step'])==4")
    source = replace(source, 'warmup=repetition==0,optimizer_step=max(1,repetition)', 'warmup=False,optimizer_step=4')
    start = "        require(loop_start and loop_stop and loop_stop['monotonic_seconds']-loop_start['monotonic_seconds']>=600,'600 productive seconds')"
    end = "        require(policy._group32k_operation is owned_root_method, 'Owned native root forward method')"
    if source.count(start) != 1 or source.count(end) != 1:
        raise ValueError('Exact continuation result boundary required')
    first, last = source.index(start), source.index(end)
    if first >= last:
        raise ValueError('Continuation result boundary order')
    source = source[:first]+'''        require(len(rows) == 1 and repetition == 0, 'One genuine continuation update')
        require(all(bool(torch.isfinite(p).all()) and all(bool(torch.isfinite(optimizer.state[p][key]).all()) for key in ('exp_avg','exp_avg_sq')) for p in selected), 'Finite continuation state')
        result = dict(schema='large_sft_common_state_continuation_v1', rank=rank,
            rows=rows, continuation_complete=True, continuation_updates=1, optimizer_steps=4,
            attention_calls=calls, raw_gathers=len(runtime.transport.collectives),
            arithmetic=useful, actual_input_tokens=len(ids), supervised_tokens=len(target_positions),
            numerical_qualified=False, training_quality_qualified=False,
            scope='One original clipped AdamW update from common native step3; no sustained MFU claim')
        export_training_state(selected,parameter_names,optimizer,output,rank,gather_adapters=False)
        final_digest = adapter_digest()
        digests = [None]*6
        dist.all_gather_object(digests, final_digest)
        require(final_digest != initial_digest and len(set(digests)) == 1, 'Changed identical all-six adapters')
        result.update(original_adapter_sha256=initial_digest,postupdate_adapter_sha256=final_digest)
        _continuation.completed(locals())
        _evaluate_quality(locals())
'''+source[last:]
    source = replace(source, '    witness = rank_leases(output, plan)', '    witness = _check_rank_lease(output, plan)')
    source = replace(source, "        candidate = load(HERE / 'baseline32k-large-natural-attention-v1.py', 'attention32k_natural_long')",
        '        candidate = _attention_provider')
    ast.parse(source)
    return source


def validate_plan(plan):
    if (plan['mode'] != 'continuation' or plan['attention'] not in ('native','native_pack')
        or plan['updates'] != 1 or plan['minimum_seconds'] != 0
        or plan.get('diagnostic_seed') != 7 or plan.get('diagnostic_attention_captures') != []
        or plan['diagnostic_restart']['completed_native_updates'] != 3
        or plan['cost']['worker_seconds'] > 450 or plan['cost']['controller_seconds'] > 480
        or set(plan['cost']['allocator_bytes'].values()) != {22*2**30}
        or not plan.get('quality_fixture') or not plan['root_admission'].get('admitted')):
        raise ValueError('Bounded step-three continuation with unchanged held-out fixture required')
    attempt = plan['root_admission'].get('attempt_id')
    if not isinstance(attempt, str) or uuid.UUID(hex=attempt).hex != attempt:
        raise ValueError('Canonical hexadecimal UUID attempt identity required')
    base.validate_plan(dict(plan, mode='pilot', attention='native'))
    restart = plan['diagnostic_restart']
    for key in ('metadata','payload'):
        if plan['source_sha256'].get(restart[key]) != restart[key+'_sha256'] or base.sha(restart[key]) != restart[key+'_sha256']:
            raise ValueError('Common full Adam checkpoint must be current and pinned')
    if restart['adapter_sha256'] != plan['diagnostic_initial_adapter_sha256']:
        raise ValueError('Common initial adapter identity differs')
    quality.load_fixture(plan)
    return plan


def rank_main(plan, output):
    native = base.load(base.RESEARCH/'baseline32k-large-sft-sustained-worker-v1.py', 'continuation_original_native')
    provider = fixed.provider('native') if plan['attention'] == 'native' else base.load(base.HERE/'large_sft_native_pack_attention.py', 'continuation_native_pack')
    continuation = Continuation(output/'diagnostics', int(os.environ['LOCAL_RANK']), plan)
    function = diagnostic.private_function(render_run(inspect.getsource(native.run)),
        {**native.__dict__, '_continuation':continuation, '_check_rank_lease':base.check_rank_lease,
         '_attention_provider':provider, '_evaluate_quality':quality.evaluate}, 'run', str(__file__)+':run')
    function(plan, output)


def render_controller(source):
    replace = diagnostic.replace_once
    source = replace(source, '        assert trainer.returncode == 0 and released, "Training failed; inspect retained rank errors"',
        '        assert trainer.returncode == 0, "Continuation failed; inspect retained rank errors"')
    source = replace(source, '        assert all(r["cleanup_complete"] and r["optimizer_steps"] >= plan["updates"] for r in results)',
        '        assert all(r["cleanup_complete"] and r["continuation_complete"] and r["continuation_updates"] == 1 and r["optimizer_steps"] == 4 for r in results)')
    source = replace(source, 'summary.update(passed=True, updates=results[0]["optimizer_steps"], numerical_qualified=False,',
        'summary.update(passed=True, continuation_complete=True, continuation_updates=1, optimizer_steps=4, numerical_qualified=False,')
    ast.parse(source)
    return source


def main():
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
