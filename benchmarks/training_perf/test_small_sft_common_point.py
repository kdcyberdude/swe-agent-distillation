"""Observe before accumulation, preserve owners, and compile exact private edits."""
import ast
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

import small_sft_common_point as candidate
import small_sft_common_point_run as worker
from small_sft_run import load


def test_capture_precedes_post_accumulate_reduction_without_changing_gradients():
    parameters = [torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(3))]

    def reduce(parameter):
        parameter.grad.mul_(6)

    handles = [p.register_post_accumulate_grad_hook(reduce) for p in parameters]
    with candidate.capture(torch, parameters) as observed:
        (parameters[0].sum()*3+parameters[1].sum()*5).backward()
    values = observed.cpu()
    assert torch.equal(values[0], torch.full((2,), 3.))
    assert torch.equal(values[1], torch.full((3,), 5.))
    assert torch.equal(parameters[0].grad, torch.full((2,), 18.))
    assert torch.equal(parameters[1].grad, torch.full((3,), 30.))
    assert set(observed.order) == {0, 1} and not observed.handles
    for handle in handles:
        handle.remove()


def test_candidate_scope_keeps_original_checkpoint_contexts_and_restores_on_failure():
    class Text:
        calls = 0

        def gradient_checkpointing_enable(self):
            self.calls += 1

    text = Text()
    text.config = SimpleNamespace(num_kv_shared_layers=20)
    original_checkpoint = partial(checkpoint, use_reentrant=False)
    text.layers = []
    for i in range(35):
        modules = {name: torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16).requires_grad_(False)
                   for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj')}
        text.layers.append(SimpleNamespace(mlp=torch.nn.Identity(), gradient_checkpointing=True,
            _gradient_checkpointing_func=original_checkpoint,
            self_attn=SimpleNamespace(**modules, is_kv_shared_layer=i >= 15)))
    original_enable = Text.gradient_checkpointing_enable
    outputs = {}
    state = dict(outputs=outputs, bytes=0, replay=False)
    with pytest.raises(RuntimeError, match='partial'):
        with candidate.candidate_scope(torch, SimpleNamespace(Gemma4TextModel=Text), text, state,
                                       dict(input_ids=[0]*7, loss_start=4)) as stats:
            assert text.calls == 0 and stats['projections']['selected_modules'] == 100
            assert state['outputs'] is not outputs
            assert text.layers[15]._gradient_checkpointing_func.__wrapped__ is original_checkpoint
            raise RuntimeError('partial')
    assert state['outputs'] is outputs and Text.gradient_checkpointing_enable is original_enable
    assert stats['roots']['restored'] and stats['projections']['restored']
    assert all(layer._gradient_checkpointing_func is original_checkpoint for layer in text.layers)
    assert all('forward' not in getattr(layer.self_attn, name).__dict__
               for layer in text.layers for name in ('q_proj', 'k_proj', 'v_proj', 'o_proj'))


def test_private_training_and_loader_edits_compile_without_changing_sources():
    here = Path(worker.__file__).parent
    original = load(here/'sft.py', 'common_point_cpu_native')
    old_main = original.main
    configured = candidate.configure_sft(original)
    assert configured.main is not old_main and configured.main.__globals__['_shadow'] is candidate
    assert len(configured.common_point_source_sha256) == 64
    source = worker.rewrite((here/'small_sft_forward_cache_run.py').read_text())
    tree = ast.parse(source)
    tables = [ast.literal_eval(node.value) for node in ast.walk(tree)
              if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == 'edits' for target in node.targets)]
    assert len(tables) == 1
    bank = (here/'research/small_sft_util50_bank12_run.py').read_text()
    for before, after in tables[0]:
        assert bank.count(before) == 1
        bank = bank.replace(before, after, 1)
    compile(bank, 'common-point-loader', 'exec')
    assert bank.count('_shadow.configure_sft(module)') == 1
    assert '_configure_cache=configure, _shadow=_shadow' in source
    assert not torch.cuda.is_initialized()
