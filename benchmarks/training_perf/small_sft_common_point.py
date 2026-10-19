"""Native/candidate local gradients at identical weights; no performance claim."""
from contextlib import contextmanager
import hashlib
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import small_sft_compressed_mlp_scratch_cache as native
import small_sft_late_roots as roots
from small_sft_late_outputs_cache import Outputs
import small_sft_projection_cache as projections
from small_sft_late_storage_gradients import compare, LIMITS


_active = None


class Capture:
    def __init__(self, torch, parameters):
        self.torch, self.values, self.order, self.handles = torch, {}, [], []
        for index, parameter in enumerate(parameters):
            def record(gradient, index=index):
                assert index not in self.values
                # Enqueue before AccumulateGrad/DDP reduction; avoid a CPU sync
                # in the hook, which would substantially perturb scheduling.
                self.values[index] = gradient.detach().clone(memory_format=torch.contiguous_format)
                self.order.append(index)
                return None
            self.handles.append(parameter.register_hook(record))

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def cpu(self):
        self.values = {index: value.cpu().contiguous() for index, value in self.values.items()}
        return self.values


@contextmanager
def capture(torch, parameters):
    result = Capture(torch, parameters)
    try:
        yield result
    finally:
        result.close()


def digest(torch, parameters):
    result = hashlib.sha256()
    for value in parameters:
        result.update(value.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return result.hexdigest()


@contextmanager
def candidate_scope(torch, gemma, text, state, example):
    """Install tested helpers on an already configured, drained native model."""
    cls = gemma.Gemma4TextModel
    old_enable = cls.gradient_checkpointing_enable
    had_enable = 'gradient_checkpointing_enable' in cls.__dict__
    old_outputs = state['outputs']
    assert not old_outputs and state['bytes'] == 0 and not state['replay']

    def keep_existing(text, *args, **kwargs):
        return None

    # Keep all original checkpoint contexts. The helpers' post-enable install
    # steps run without reinstalling those contexts or constructing a model.
    cls.gradient_checkpointing_enable = keep_existing
    outputs = Outputs(torch, {layer.mlp: i for i, layer in enumerate(text.layers)}, example)
    try:
        with roots.binding(torch, gemma, example=example) as root_stats:
            with projections.install(torch, gemma, state, example) as cache:
                text.gradient_checkpointing_enable()
                state['outputs'] = outputs
                try:
                    yield dict(roots=root_stats, outputs=outputs.stats, projections=cache.stats)
                    assert not outputs and outputs.stats['bytes'] == outputs.stats['logical_bytes'] == 0
                    assert outputs.stats['saved'] == outputs.stats['reused'] == 20
                finally:
                    state['outputs'] = old_outputs
    finally:
        assert cls.gradient_checkpointing_enable is keep_existing
        if had_enable:
            cls.gradient_checkpointing_enable = old_enable
        else:
            del cls.gradient_checkpointing_enable


def comparisons(torch, names, reference, actual, order):
    assert set(reference) == set(actual) == set(range(100))
    rows = [dict(parameter=names[i], **compare(torch, reference[i], actual[i])) for i in range(100)]
    ref2 = sum(row['reference_squared_L2'] for row in rows)
    error2 = sum(row['error_squared_L2'] for row in rows)
    failed = [names[i] for i in order if not rows[i]['passed']]
    changed = [names[i] for i in order if rows[i]['different']]
    return dict(passed=not failed, relative_L2=(error2/max(ref2, 1e-300))**.5,
                exact_parameters=sum(row['different'] == 0 for row in rows),
                first_over_limit_in_native_backward_order=failed[0] if failed else None,
                first_changed_in_native_backward_order=changed[0] if changed else None,
                rows=rows)


def compare_step(torch, policy, hidden, head, config, ids, positions, parameters,
                 names, observed, repetition, selected, targets, world, native_loss):
    active = _active
    assert active is not None and len(parameters) == len(names) == len(observed.values) == 100
    assert repetition not in active.steps and len(ids) == len(active.example['input_ids'])
    text = (policy.module if hasattr(policy, 'module') else policy).text_model
    native_local = observed.cpu()
    native_global = [p.grad.detach().clone() for p in parameters]
    global_cpu = {i: g.cpu().contiguous() for i, g in enumerate(native_global)}
    weights = digest(torch, parameters)
    record = dict(repetition=repetition, common_adapter_sha256=weights, native_loss=native_loss,
                  native_backward_order=observed.order, comparisons={})
    path = active.output/f'rank{active.rank}.common-point.step{repetition}.json'

    def persist():
        path.write_text(json.dumps(record, indent=2, allow_nan=False)+'\n')

    persist()
    try:
        for label in (('candidate', 'native_repeat') if repetition in (0, 6) else ('candidate',)):
            policy.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            scope = (candidate_scope(torch, active.gemma, text, active.state, active.example)
                     if label == 'candidate' else null_scope())
            with scope as cache_stats:
                states = hidden(ids)
                logprobs = selected(states, head, ids, positions, chunk_size=128,
                                    softcap=config.final_logit_softcapping)
                loss = -logprobs.sum()*world/targets
                with capture(torch, parameters) as local:
                    loss.backward()
                value = float(loss.detach())
                del states, logprobs, loss
            torch.cuda.synchronize()
            assert digest(torch, parameters) == weights
            assert not active.state['outputs'] and active.state['bytes'] == 0 and not active.state['replay']
            local_values = local.cpu()
            reduced = {i: p.grad.detach().cpu().contiguous() for i, p in enumerate(parameters)}
            record['comparisons'][label] = dict(loss=value, loss_difference=value-native_loss,
                local=comparisons(torch, names, native_local, local_values, observed.order),
                reduced=comparisons(torch, names, global_cpu, reduced, observed.order),
                cache=cache_stats, candidate_backward_order=local.order)
            persist()
    finally:
        with torch.no_grad():
            for p, gradient in zip(parameters, native_global):
                if p.grad is None:
                    p.grad = gradient
                else:
                    p.grad.copy_(gradient)
        assert digest(torch, parameters) == weights
    record['native_gradients_restored'] = True
    persist()
    active.steps[repetition] = record


@contextmanager
def null_scope():
    yield None


def configure_sft(module):
    original = inspect.getsource(module.main)
    before = '''                with torch.profiler.record_function("SFT/backward"):
                    loss.backward()'''
    after = '''                with torch.profiler.record_function("SFT/backward"):
                    with _shadow.capture(torch, parameters) as _local:
                        loss.backward()
                    del states, logprobs
                    _shadow.compare_step(torch, policy, hidden, head, config, ids, positions,
                        parameters, parameter_names, _local, repetition, resum.selected_logprobs,
                        data["global_target_tokens"], world, float(loss.detach()))'''
    flag = '"diagnostic_timing": bool((args.profile and args.profile_repetition > 0) or (args.capture_attention and args.capture_repetition > 0))'
    changed = original
    edits = [(before, after), (flag, '"diagnostic_timing": True')]
    for old, new in edits:
        assert changed.count(old) == 1, old
        changed = changed.replace(old, new, 1)
    inverse = changed
    for old, new in reversed(edits):
        inverse = inverse.replace(new, old, 1)
    assert inverse == original
    namespace = {**vars(module), '_shadow': sys.modules[__name__]}
    exec(compile(changed, __file__+':sft-main', 'exec'), namespace)
    module.main = namespace['main']
    module.common_point_source_sha256 = hashlib.sha256(changed.encode()).hexdigest()
    return module


@contextmanager
def binding(torch, gemma, **kwargs):
    global _active
    import os
    assert _active is None
    rank = int(os.environ.get('LOCAL_RANK', '0'))
    fixture = Path(__file__).parent/'research/e2b-sft-32k-context-resume-20261011-long-e2b-v1.json'
    example = json.loads(fixture.read_text())['examples'][rank]
    output = Path(kwargs['output'])
    with native.binding(torch, gemma, **kwargs) as state:
        active = SimpleNamespace(state=state, gemma=gemma, example=example, rank=rank,
                                 output=output, steps={})
        _active = active
        try:
            yield state
        finally:
            _active = None
            (output/f'rank{rank}.common-point.json').write_text(json.dumps(dict(
                complete=sorted(active.steps) == list(range(8)), repetitions=sorted(active.steps),
                limits=LIMITS, restored=True,
                scope='Native/candidate gradients at identical adapter weights before each native optimizer update. '
                      'Tensor hooks clone local gradients before AccumulateGrad/DDP, copy to CPU only after backward. '
                      'Native-repeat calibration at warm and measured update6; all extra gradients discarded. '
                      'Diagnostic only: extra passes, empty_cache and observations preclude MFU/timing claims. '
                      'No model or gradient binary written by the observer; normal native gradient receipts retained.'), indent=2)+'\n')
