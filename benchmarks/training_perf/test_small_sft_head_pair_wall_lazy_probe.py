"""Retain all63 samples and verify the actual SFT initialization mode."""
import ast
import inspect
from pathlib import Path

from benchmarks.training_perf import small_sft_head_pair_wall_lazy_probe as probe
from benchmarks.training_perf import test_small_sft_head_pair_wall_repeat_probe as repeated


def test_lazy_repeat_preserves_work_completion_and_all_samples(monkeypatch):
    monkeypatch.setattr(repeated, 'probe', probe)
    repeated.test_repeat_source_and_async_completion_preserve_original_wall_contract(monkeypatch)
    repeated.test_joint_samples_include_last_outlier_and_both_ranks()


def test_probe_matches_sft_lazy_binding_and_keeps_batched_device_contract():
    here = Path(__file__).resolve().parent
    def initializations(source):
        return [n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.Call)
                and isinstance(n.func, ast.Attribute) and n.func.attr == 'init_process_group'
                and n.args and isinstance(n.args[0], ast.Constant) and n.args[0].value == 'nccl']
    actual = initializations((here/'sft.py').read_text())
    changed = probe.rewrite(inspect.getsource(probe.parent.main))
    candidate = initializations(changed)
    assert len(actual) == len(candidate) == 1
    assert all(k.arg != 'device_id' for call in actual+candidate for k in call.keywords)
    assert 'torch.cuda.set_device(rank)' in changed
    assert 'from small_sft_head_pair_batched import HeadPair' in changed
    assert "group_initialization='lazy_like_SFT'" in changed
