"""Paired current-path operation trace; no policy arithmetic changes or update."""

from datetime import timedelta
import os
from pathlib import Path
import time
import traceback
from types import FunctionType

import torch
import torch.distributed as dist

import natural17_hidden_crossover_v2 as prior
from learner_suffix_discriminator_v2 import atomic_new_json

IDENT = 'NATURAL17OPERATIONTRACE1'
UNIT = 'grpo-lab-natural17operationtrace1.service'
O = prior.R / 'grpo_workstation_lab/experiments' / IDENT
POSITIONS = (0, 1023, 1024, 1350, 1389)
SHARED_LENGTH = 1394


def tensor_output(output):
    value = output[0] if isinstance(output, tuple) else output
    if not isinstance(value, torch.Tensor) or value.ndim < 3 or value.shape[0] != 1:
        raise ValueError('Expected batch-one sequence-aligned tensor')
    return value


def difference_metrics(left, right):
    if left.shape != right.shape or left.dtype != right.dtype:
        raise ValueError('Paired operation tensor geometry or dtype differs')
    total, changed, maximum, first = 0.0, 0, 0.0, None
    for start in range(0, left.shape[1], 256):
        delta = (left[:, start:start+256].float() - right[:, start:start+256].float()).abs()
        if not torch.isfinite(delta).all():
            raise ValueError('Nonfinite operation difference')
        total += delta.sum().item()
        changed += int(torch.count_nonzero(delta))
        maximum = max(maximum, delta.max().item())
        nonzero = torch.nonzero(delta.flatten(2).amax(dim=2)[0]).flatten()
        if first is None and nonzero.numel():
            first = start + int(nonzero[0])
    return {'mean_abs': total / left.numel(), 'max_abs': maximum,
            'changed_values': changed, 'first_changed_row': first}


class OperationTrace:
    """Capture full first-layer prefix and a few rows elsewhere on CPU."""

    def __init__(self, shared_length=SHARED_LENGTH, positions=POSITIONS):
        self.shared_length, self.positions = shared_length, tuple(positions)
        self.current = None
        self.values, self.shapes, self.offsets, self.order = {}, {}, {}, {}

    def begin(self, label):
        if label in self.values:
            raise ValueError('Trace phase already exists')
        self.current = label
        self.values[label], self.shapes[label], self.offsets[label], self.order[label] = {}, {}, {}, []

    def receive(self, name, value):
        value = tensor_output(value)
        label = self.current
        if label is None:
            raise ValueError('Trace phase not selected')
        offset = self.offsets[label].get(name, 0)
        self.offsets[label][name] = offset + value.shape[1]
        self.shapes[label].setdefault(name, []).append(list(value.shape))
        if name not in self.values[label]:
            self.order[label].append(name)
            self.values[label][name] = []
        if name.startswith('layer_00.') or name == 'embedding.output':
            count = max(0, min(value.shape[1], self.shared_length-offset))
            rows = value[:, :count]
        else:
            local = [position-offset for position in self.positions
                     if offset <= position < offset+value.shape[1]]
            rows = value.index_select(1, torch.tensor(local, device=value.device, dtype=torch.long))
        if rows.shape[1]:
            self.values[label][name].append(rows.detach().to('cpu', copy=True).contiguous())

    def compare(self):
        if set(self.values) != {'full', 'midpoint'}:
            raise ValueError('Both trace phases required')
        if self.order['full'] != self.order['midpoint']:
            raise ValueError('Paired operation order differs')
        results = []
        for name in self.order['full']:
            full = torch.cat(self.values['full'].pop(name), dim=1)
            midpoint = torch.cat(self.values['midpoint'].pop(name), dim=1)
            expected = self.shared_length if name.startswith('layer_00.') or name == 'embedding.output' else len(self.positions)
            if full.shape[1] != expected:
                raise ValueError(f'Incomplete captured rows for {name}')
            result = {'operation': name, 'captured_rows': expected,
                      'full_call_shapes': self.shapes['full'][name],
                      'midpoint_call_shapes': self.shapes['midpoint'][name],
                      **difference_metrics(full, midpoint)}
            if expected == self.shared_length and result['first_changed_row'] is not None:
                position = result['first_changed_row']
                result['first_changed_token_position'] = position
                result['first_changed_row_full_first8'] = full[0, position].flatten()[:8].float().tolist()
                result['first_changed_row_midpoint_first8'] = midpoint[0, position].flatten()[:8].float().tolist()
            elif result['first_changed_row'] is not None:
                result['first_changed_token_position'] = self.positions[result['first_changed_row']]
            results.append(result)
        return results


def install_hooks(policy, trace):
    handles = []

    def capture(name, capture_inputs=False):
        def hook(_module, args, kwargs, output):
            if capture_inputs:
                inputs = args[0] if args else kwargs['hidden_states']
                trace.receive(name+'.input', inputs)
            trace.receive(name+'.output', output)
        return hook

    def add(name, module, capture_inputs=False):
        handles.append(module.register_forward_hook(capture(name, capture_inputs), with_kwargs=True))

    add('embedding', policy.text_model.embed_tokens)
    for index, layer in enumerate(policy.text_model.layers):
        prefix = f'layer_{index:02d}'
        for name in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm',
                     'post_feedforward_layernorm'):
            add(prefix+'.'+name, getattr(layer, name))
        for name in ('q_proj', 'k_proj', 'v_proj', 'q_norm', 'k_norm', 'v_norm', 'o_proj'):
            module = getattr(layer.self_attn, name, None)
            if module is None:
                continue
            add(prefix+'.attention.'+name, module, index == 0 and name.endswith('_proj'))
            if name in ('q_proj', 'v_proj'):
                add(prefix+'.attention.'+name+'.base_layer', module.base_layer, index == 0)
        add(prefix+'.attention', layer.self_attn)
        for name in ('gate_proj', 'up_proj', 'down_proj'):
            add(prefix+'.mlp.'+name, getattr(layer.mlp, name), index == 0)
        add(prefix+'.mlp', layer.mlp)
        add(prefix, layer)
    add('final_norm', policy.text_model.norm)
    return handles


def run():
    manifest, case = FunctionType(prior.gate.__code__,
        {**prior.__dict__, 'IDENT': IDENT, 'UNIT': UNIT, 'O': O})()
    rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(rank)
    identity = prior.verify_rank_gpu(rank)
    dist.init_process_group('nccl', timeout=timedelta(minutes=20))
    started = time.monotonic()
    metadata = {'rank': rank, **identity, 'worker_pid': os.getpid(),
        'worker_start_ticks': int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
        'invocation_id': os.environ['INVOCATION_ID'], 'source_sha256': manifest['source_sha256'],
        'optimizer_steps': 0, 'policy_arithmetic_changed': False, 'policy_numerical_qualified': False}
    atomic_new_json(O/f'rank_{rank}_started.json', metadata)
    try:
        policy = prior.factory.make_policy(prior.controls.BASE)
        policy, _ = prior.factory.init_policy(policy, prior.controls.BASE)
        policy.eval()
        ids = torch.tensor(case['prompt']+case['generated'], device='cuda', dtype=torch.long)
        positions = torch.tensor(case['action_positions'], device='cuda', dtype=torch.long)
        assert (ids.numel(), positions.numel()) == (1485, 183)
        trace = OperationTrace()
        hooks = install_hooks(policy, trace)
        scores = {}
        try:
            with torch.no_grad():
                for label, count in [('full', 183), ('midpoint', 92)]:
                    trace.begin(label)
                    hidden = policy(ids[:1302+count][None]).squeeze(0)
                    scores[label] = prior.scoring.selected_logprobs(hidden, policy.lm_head,
                        ids[:1302+count], positions[:count], chunk_size=8,
                        softcap=policy.config.final_logit_softcapping).tolist()
                    atomic_new_json(O/f'rank_{rank}_{label}_forward_complete.json',
                        {**metadata, 'phase': label, 'elapsed_seconds': time.monotonic()-started})
                    del hidden
        finally:
            for hook in hooks:
                hook.remove()
        operations = trace.compare()
        earliest = next((row for row in operations if row['changed_values']), None)
        atomic_new_json(O/f'rank_{rank}_result.json', {**metadata, 'status': 'paired_operation_trace_complete',
            'elapsed_seconds': time.monotonic()-started, 'operations': operations,
            'earliest_captured_divergence': earliest, 'native_action_scores': scores,
            'actor_full_scores': case['server_scores'], 'sample_token_positions': POSITIONS,
            'full_first_layer_prefix_tokens': SHARED_LENGTH,
            'peak_cuda_allocated_bytes': torch.cuda.max_memory_allocated(rank),
            'thresholds_unchanged': {'mean_abs': .02, 'max_abs': .1},
            'scope': 'Earliest captured operation, not proof of all uncaptured rotary or kernel intermediates'})
    except Exception:
        atomic_new_json(O/f'rank_{rank}_failure.json', {**metadata, 'error': traceback.format_exc(limit=40)})
        raise
    finally:
        dist.destroy_process_group()


if __name__ == '__main__':
    run()
