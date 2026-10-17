"""The row-count seam must retain native transport roles and reject source drift."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import small_sft_forward_cache_16k as candidate
import small_sft_forward_cache_16k_run as worker

HERE = Path(__file__).resolve().parent


def test_real_bank_selects_16k_and_keeps_caller_contract():
    module = candidate.bank16(HERE / 'research/small_sft_util50_bank12_binding.py', 'test_bank16')
    module.original_load = lambda path, name: SimpleNamespace(PeerMLP=lambda *args: args)
    transport = module.base.load(HERE / 'research/small_sft_util50_peer_bank.py', 'test_transport')
    assert transport.PeerMLP('torch', 'dist', 2, 8192) == ('torch', 'dist', 2, 16384)
    with pytest.raises(AssertionError):
        transport.PeerMLP('torch', 'dist', 2, 12288)
    assert 35 * 16384 * 1536 * 2 <= 2 * 2**30


def test_runner_changes_only_binding_and_recorded_row_count():
    source = (HERE / 'small_sft_forward_cache_run.py').read_text()
    changed = worker.rewrite(source)
    compile(changed, 'selected16k', 'exec')
    assert changed.replace("'../small_sft_forward_cache_16k.py'", "'../small_sft_forward_cache.py'").replace(
        'Original head4/head1 R16384 BF16/F32 recipe',
        'Original head4/head1 R12288 BF16/F32 recipe') == source
    with pytest.raises(ValueError):
        worker.rewrite(source.replace("'../small_sft_forward_cache.py'", "'unexpected.py'"))


def test_bank_rejects_provider_drift(tmp_path):
    path = tmp_path / 'provider.py'
    path.write_text('return original(torch,dist,rank,4096)')
    with pytest.raises(ValueError):
        candidate.bank16(path, 'drifted_bank')
