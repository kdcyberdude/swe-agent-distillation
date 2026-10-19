"""Capture worker composition; unchanged capture byte/gradient proofs are reused."""
from contextlib import contextmanager
from pathlib import Path

import small_sft_head_pair_documents_capture as candidate


def test_each_rank_wraps_the_native_main_after_attention_configuration(monkeypatch, tmp_path):
    calls = []
    @contextmanager
    def binding(torch, gemma, path):
        calls.append(('enter', torch, gemma, path))
        try:yield
        finally:calls.append(('exit', path))
    monkeypatch.setattr(candidate.capture, 'binding', binding)
    torch, gemma = object(), object()
    for rank in range(6):
        def main():
            calls.append(('main', rank))
            return rank+17
        run = candidate.configure(main, torch=torch, gemma=gemma, output=tmp_path, rank=rank)
        assert run() == rank+17
        folder = tmp_path.with_name(tmp_path.name+'-inputs')/f'capture-rank{rank}'
        assert folder.parent != tmp_path
        assert calls[-3:] == [('enter', torch, gemma, folder),
                             ('main', rank), ('exit', folder)]


def test_actual_current_worker_composes_with_capture_and_state_binary_suppression():
    source = Path(candidate.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = candidate.rewrite(source)
    compile(changed, 'all-document-capture-worker', 'exec')
    assert changed.count('module.main = _capture_native(module.main)') == 1
    assert '_capture_native=_capture_native' in changed
    assert "'../small_sft_compressed_mlp_scratch_cache.py'" in changed
    assert 'observe=False' in changed and '_residual_scope(residual_rms,torch,gemma)' in changed
    assert 'small_sft_late_outputs_cache.py' not in changed and 'small_sft_projection_cache.py' not in changed
