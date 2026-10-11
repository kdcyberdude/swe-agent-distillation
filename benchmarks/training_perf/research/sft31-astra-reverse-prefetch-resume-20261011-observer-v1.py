"""Post-terminal scalar-only state diagnostics; no tensor hooks or exports."""
import json
import math
from pathlib import Path


def require(value, message):
    if not value:
        raise ValueError(message)


class Capture:
    def __init__(self, arm, plan, output, example):
        require(arm == 'candidate', 'Current placement/cache arm only')
        self.plan, self.output, self.example = plan, Path(output), example
        self.exported, self.marker_value = False, None

    def install(self, policy, runtime):
        self.runtime = runtime

    def marker(self, step, batch, digest, initial_sha, targets):
        if step == 0:
            return
        original = self.plan['original_corpus']['batches'][0]
        require(step == 1 and batch == 0 and digest == original['sha256']
                and targets == original['global_target_tokens'] and len(initial_sha) == 64,
                'Original Adam1 objective and initial shard identity')
        self.marker_value = [step, batch, digest, initial_sha, targets]

    def export(self, parameters, parameter_names, optimizer, output, rank):
        import torch
        require(self.runtime.done and self.runtime.completed_updates == 1
                and self.marker_value is not None and not self.exported
                and Path(output) == self.output and len(parameters) == len(parameter_names) == 220
                and len(set(parameter_names)) == 220, 'Genuine terminal original Adam1')
        rows = []
        with torch.no_grad():
            for name, parameter in zip(parameter_names, parameters):
                state = optimizer.state[parameter]
                require(int(state['step'].item()) == 1, 'Every original Adam counter is one')
                row = {'name': name, 'Adam_step': 1, 'components': {}}
                for role, value in (('parameter', parameter), ('gradient', parameter.grad),
                                    ('exp_avg', state['exp_avg']), ('exp_avg_sq', state['exp_avg_sq'])):
                    require(value is not None, 'Retained final gradient/state component')
                    local = value.to_local() if hasattr(value, 'to_local') else value
                    require(local.is_cuda, 'All productive state remains on GPU')
                    # Only four reduced scalars leave each local GPU component.
                    x = local.detach().float()
                    finite = bool(torch.isfinite(x).all().item())
                    sums = [float(v.item()) for v in (x.sum(dtype=torch.float64),
                            x.square().sum(dtype=torch.float64), x.abs().max())]
                    require(finite and all(math.isfinite(v) for v in sums), 'Finite terminal local state')
                    row['components'][role] = dict(numel=local.numel(), dtype=str(local.dtype),
                                                   finite=True, sum=sums[0], sumsq=sums[1], max_abs=sums[2])
                rows.append(row)
        require(any(row['components']['exp_avg']['max_abs'] > 0 for row in rows),
                'Adam consumed nonzero gradients; counters alone are insufficient')
        record = dict(schema='sft31_reverse_prefetch_compact_terminal_v1', rank=rank,
            actual_productive_updates=1, marker=self.marker_value, original_example=self.example,
            parameter_count=220, rows=rows, tensor_clone_bytes=0, tensor_export_bytes=0,
            local_components_finite=True, all_Adam_steps_one=True, nonzero_Adam_moment=True,
            observation_scope='after original final training synchronization and common-clock accounting',
            qualified=False, numerical_qualified=False, training_quality_qualified=False)
        target = self.output / f'rank{rank}.reverse.json'
        text = json.dumps(record, indent=2) + '\n'
        require(len(text.encode()) < 512 * 1024, 'Compact rank metadata cap')
        with target.open('x') as handle:
            handle.write(text)
        self.exported = True

    def restore(self):
        pass  # No tensor, hook, cache, descriptor, or asynchronous work owned here.


def verify(active, plan, arm, worker):
    require(arm == 'candidate' and plan['numerical_capture']['contract']['backward_prefetch'] is True,
            'Explicit reverse arm')
    expected = [(1, 'forward', layer, layer, layer != 0) for layer in range(60)]
    expected += [(2, 'backward', visit, layer, True) for visit, layer in enumerate(range(59, -1, -1)) if visit]
    expected += [(3, 'forward', layer, layer, True) for layer in range(1, 60)]
    expected += [(4, 'backward', visit, layer, True) for visit, layer in enumerate(range(59, -1, -1)) if visit]
    names = None
    for rank in range(6):
        path = active / f'rank{rank}.reverse.json'
        require(not path.is_symlink() and path.stat().st_size < 512 * 1024, 'Bounded metadata')
        row = json.loads(path.read_text())
        batch = plan['original_corpus']['batches'][0]
        example = worker._placement.witness(worker._placement.prior.load_policy(), 0, rank)
        require(row['schema'] == 'sft31_reverse_prefetch_compact_terminal_v1' and row['rank'] == rank
                and row['actual_productive_updates'] == 1 and row['marker'][:3] == [1, 0, batch['sha256']]
                and row['marker'][4] == batch['global_target_tokens'] and row['original_example'] == example
                and row['tensor_clone_bytes'] == row['tensor_export_bytes'] == 0
                and row['local_components_finite'] and row['all_Adam_steps_one']
                and row['nonzero_Adam_moment'] and not row['qualified']
                and not row['numerical_qualified'] and not row['training_quality_qualified'], 'Exact terminal contract')
        rows = row['rows']
        require(len(rows) == row['parameter_count'] == 220 and all(v['Adam_step'] == 1 for v in rows), 'Original Adam coverage')
        current_names = [v['name'] for v in rows]
        require(len(set(current_names)) == 220 and (names is None or names == current_names), 'Stable all-rank names')
        names = current_names
        for item in rows:
            require(set(item['components']) == {'parameter', 'gradient', 'exp_avg', 'exp_avg_sq'}, 'Full local finite scope')
            for component in item['components'].values():
                require(component['finite'] and component['numel'] > 0 and
                        all(math.isfinite(component[k]) for k in ('sum', 'sumsq', 'max_abs')), 'Finite compact summaries')
        raw = worker.read(active / f'raw-resident-route-rank{rank}.json')['stats']
        record = raw['two_buffer_prefetch']
        ledger = record['issue_ledger']
        require([(x['phase_serial'], x['phase'], x['visit'], x['layer'], x['async']) for x in ledger] == expected
                and [x['ordinal'] for x in ledger] == list(range(237))
                and [x['slot'] for x in ledger] == [i % 2 for i in range(237)]
                and [x['slot_epoch'] for x in ledger] == [i // 2 + 1 for i in range(237)],
                'Exact reverse layer/visit/slot/epoch collective ledger')
    require(not list(active.glob('*.safetensors')) and not list(active.glob('*.trace.json')),
            'No new operands, tensor states or traces in compact diagnostic')
