"""The new rebalance composes existing zero-replay math with the old fixed seam."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from benchmarks.training_perf import small_sft_unbind_16k as candidate

HERE = Path(__file__).resolve().parent


def test_private_loader_retains_zero_math_and_changes_only_rows():
    parent = candidate.build()
    module = parent.load(HERE/'research/small_sft_util50_bank12_binding.py', 'new_cache_bank16')
    module.original_load = lambda path, name: SimpleNamespace(PeerMLP=lambda *args: args)
    transport = module.base.load(HERE/'research/small_sft_util50_peer_bank.py', 'new_cache_transport')
    assert transport.PeerMLP('torch', 'dist', 2, 8192) == ('torch', 'dist', 2, 16384)
    assert parent._configure_math is candidate.current.configure_math
    assert 35*16384*1536*2 <= 2*2**30


def test_exact_worker_composition(monkeypatch):
    monkeypatch.syspath_prepend(str(HERE))
    path = HERE/'small_sft_unbind_16k_run.py'
    spec = importlib.util.spec_from_file_location('new_cache_bank16_worker', path)
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    source = (HERE/'small_sft_forward_cache_run.py').read_text()
    original = worker.parent.rewrite(source)
    changed = worker.rewrite(source)
    assert changed.replace("'../small_sft_unbind_16k.py'", "'../small_sft_zero_reconstruction_binding.py'", 1).replace(
        'Original head4/head1 R16384 BF16/F32 recipe', 'Original head4/head1 R12288 BF16/F32 recipe', 1) == original
    compile(changed, 'new_cache_bank16_recipe', 'exec')
