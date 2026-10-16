"""CPU wrapper contract checks; no launch,model load,or CUDA context."""
from pathlib import Path
from types import SimpleNamespace
import gc
import sys
import weakref

import pytest

import small_sft_run as runner


class Registry(dict):
    def __init__(self, original):
        super().__init__()
        self.original, self._local_mapping = original, {}

    def __getitem__(self, key):
        return self._local_mapping.get(key, self.original)

    def __setitem__(self, key, value):
        self._local_mapping[key] = value

    def __delitem__(self, key):
        del self._local_mapping[key]


def registry_fixture(monkeypatch):
    masks, native = [], []

    def create(torch, *, mask, enabled):
        assert enabled
        masks.append(mask)
        return lambda *_args: 'hybrid output'

    def load(path, name):
        assert Path(path).name == 'small_sft_attention.py'
        return SimpleNamespace(create=create)

    def original(*args, **kwargs):
        native.append((args, kwargs))
        return 'native output', None

    monkeypatch.setattr(runner, 'load', load)
    registry = Registry(original)
    return SimpleNamespace(ALL_ATTENTION_FUNCTIONS=registry), masks, native


def test_transient_hybrid_calls_global_delegation_and_exception_cleanup(monkeypatch):
    gemma, masks, native = registry_fixture(monkeypatch)
    local = SimpleNamespace(is_sliding=True, head_dim=256, sliding_window=512, is_causal=True)
    query = SimpleNamespace(shape=(1, 8, 7, 256))
    mask = SimpleNamespace(shape=(1, 1, 7, 7), requires_grad=False)
    with pytest.raises(RuntimeError, match='synthetic failure'):
        with runner.local_window(None, gemma) as calls:
            forward = gemma.ALL_ATTENTION_FUNCTIONS['sdpa']
            assert forward(local, query, None, None, mask, scaling=1.) == ('hybrid output', None)
            assert forward(local, query, None, None, mask, scaling=1.) == ('hybrid output', None)
            assert masks == [mask, mask]  # Factory executes even for the same mask.
            global_layer = SimpleNamespace(is_sliding=False)
            assert forward(global_layer, query, None, None, None, scaling=.5, extra=11) == ('native output', None)
            assert native[0][1] == {'dropout': 0., 'scaling': .5, 'extra': 11}
            assert calls == {'local': 2, 'global': 1}
            raise RuntimeError('synthetic failure')
    assert not gemma.ALL_ATTENTION_FUNCTIONS._local_mapping


def test_registry_does_not_retain_previous_mask(monkeypatch):
    class Mask:
        shape, requires_grad = (1, 1, 7, 7), False

    def create(torch, *, mask, enabled):
        return lambda *_args: tuple(mask.shape)

    monkeypatch.setattr(runner, 'load', lambda *_args: SimpleNamespace(create=create))
    gemma = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=Registry(lambda *_args, **_kwargs: None))
    local = SimpleNamespace(is_sliding=True, head_dim=256, sliding_window=512, is_causal=True)
    query = SimpleNamespace(shape=(1, 8, 7, 256))
    with runner.local_window(None, gemma):
        selected_mask = Mask()
        ref = weakref.ref(selected_mask)
        output, _ = gemma.ALL_ATTENTION_FUNCTIONS['sdpa'](local, query, None, None, selected_mask, scaling=1.)
        del selected_mask
        gc.collect()
        assert output == (1, 1, 7, 7) and ref() is None


@pytest.mark.parametrize('changed', [{'dropout': .1}, {'scaling': .5}, {'softcap': 1.}, {'output_attentions': True}])
def test_rejects_unqualified_attention_contract(monkeypatch, changed):
    gemma, masks, _ = registry_fixture(monkeypatch)
    local = SimpleNamespace(is_sliding=True, head_dim=256, sliding_window=512, is_causal=True)
    query = SimpleNamespace(shape=(1, 8, 7, 256))
    mask = SimpleNamespace(shape=(1, 1, 7, 7), requires_grad=False)
    with runner.local_window(None, gemma):
        kwargs = {'scaling': 1., **changed}
        with pytest.raises(ValueError, match='fixed unpadded'):
            gemma.ALL_ATTENTION_FUNCTIONS['sdpa'](local, query, None, None, mask, **kwargs)
    assert not masks


@pytest.mark.parametrize('options', [['--attention-cache'], ['--repeats', '0'], ['--repeats', '33'], ['--profile-rank', '6']])
def test_rejects_invalid_run_before_loading_framework(monkeypatch, tmp_path, options):
    monkeypatch.setattr(sys, 'argv', ['small_sft_run.py', '--output', str(tmp_path), *options])
    with pytest.raises(SystemExit) as error:
        runner.main()
    assert error.value.code == 2


@pytest.mark.parametrize('candidate,cache', [('baseline', False), ('hybrid', False), ('hybrid', True), ('overlap', False), ('overlap', True), ('fused', False), ('fused', True), ('bmm', False), ('bmm', True), ('optimized', False), ('optimized', True)])
def test_default_and_optin_selection_then_fixture_checksum_guard(monkeypatch, tmp_path, candidate, cache):
    selected = []
    original = runner.argparse.ArgumentParser.parse_args

    def parse(parser, *args, **kwargs):
        result = original(parser, *args, **kwargs)
        selected.append((result.candidate, result.attention_cache))
        return result

    monkeypatch.setattr(runner.argparse.ArgumentParser, 'parse_args', parse)
    monkeypatch.setitem(sys.modules, 'gpu_queue', SimpleNamespace(UUIDS=['GPU-cpu-test'] * 6))
    monkeypatch.setenv('LOCAL_RANK', '2')
    monkeypatch.setenv('WORLD_SIZE', '6')
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', ','.join(['GPU-cpu-test'] * 6))
    monkeypatch.setenv('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
    monkeypatch.delenv('PYTORCH_CUDA_ALLOC_CONF', raising=False)
    monkeypatch.delenv('CUBLAS_WORKSPACE_CONFIG', raising=False)
    fixture = tmp_path / 'changed.json'
    fixture.write_text('{}')
    monkeypatch.setattr(runner, 'INPUTS', fixture)
    options = [] if candidate == 'baseline' else ['--candidate', candidate]
    if cache:
        options.append('--attention-cache')
    monkeypatch.setattr(sys, 'argv', ['small_sft_run.py', '--output', str(tmp_path), *options])
    with pytest.raises(ValueError, match='fixture checksum'):
        runner.main()
    assert selected == [(candidate, cache)]


def test_write_does_not_overwrite_receipt(tmp_path):
    destination = tmp_path / 'receipt.json'
    runner.write(destination, {'candidate': 'baseline'})
    original = destination.read_bytes()
    with pytest.raises(FileExistsError):
        runner.write(destination, {'candidate': 'hybrid'})
    assert destination.read_bytes() == original


@pytest.mark.parametrize('capability,expected', [((8, 9), 8), ((12, 0), None)])
@pytest.mark.parametrize('candidate', ['overlap', 'fused'])
def test_overlap_dispatch_preserves_mask_and_selects_architecture_split(monkeypatch, capability, expected, candidate):
    masks, selected_splits = [], []
    def load(path, name):
        if path.name == 'small_sft_global_attention.py':
            def create(torch, *, splits, enabled):
                assert enabled
                selected_splits.append(splits)
                return lambda *_args: 'global output'
            return SimpleNamespace(create=create)
        assert path.name == ('small_sft_flash_attention.py' if candidate == 'fused' else 'small_sft_overlap_attention.py')
        def create(torch, *, mask, enabled):
            assert enabled
            masks.append(mask)
            return lambda *_args: 'local output'
        return SimpleNamespace(create=create)
    monkeypatch.setattr(runner, 'load', load)
    torch = SimpleNamespace(cuda=SimpleNamespace(get_device_capability=lambda: capability))
    gemma = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=Registry(lambda *_args, **_kwargs: None))
    local = SimpleNamespace(is_sliding=True, head_dim=256, sliding_window=512, is_causal=True)
    global_layer = SimpleNamespace(is_sliding=False, head_dim=512, is_causal=True)
    query = SimpleNamespace(shape=(1, 8, 7, 256))
    mask = SimpleNamespace(shape=(1, 1, 7, 7), requires_grad=False)
    with runner.local_window(torch, gemma, candidate) as calls:
        selected = gemma.ALL_ATTENTION_FUNCTIONS['sdpa']
        assert selected(local, query, None, None, mask, scaling=1.) == ('local output', None)
        assert selected(global_layer, None, None, None, None, scaling=1.) == ('global output', None)
        with pytest.raises(ValueError, match='global causal'):
            selected(global_layer, None, None, None, mask, scaling=1.)
        assert masks == [mask] and selected_splits == [20 if candidate == 'fused' and expected is None else expected]
        assert calls == {'local': 1, 'global': 2}
    assert not gemma.ALL_ATTENTION_FUNCTIONS._local_mapping


@pytest.mark.parametrize("candidate,provider", [("bmm", "small_sft_bmm_attention.py"), ("optimized", "small_sft_score_attention.py")])
def test_bmm_dispatch_uses_native_primal_provider_and_flash_local(monkeypatch, candidate, provider):
    loaded = []
    def load(path, name):
        loaded.append(path.name)
        if path.name == provider:
            return SimpleNamespace(create=lambda torch, *, enabled: lambda *_args: 'bmm global')
        assert path.name == 'small_sft_flash_attention.py'
        return SimpleNamespace(create=lambda torch, *, mask, enabled: lambda *_args: 'flash local')
    monkeypatch.setattr(runner, 'load', load)
    gemma = SimpleNamespace(ALL_ATTENTION_FUNCTIONS=Registry(lambda *_args, **_kwargs: None))
    local = SimpleNamespace(is_sliding=True, head_dim=256, sliding_window=512, is_causal=True)
    global_layer = SimpleNamespace(is_sliding=False, head_dim=512, is_causal=True)
    query = SimpleNamespace(shape=(1, 8, 7, 256))
    mask = SimpleNamespace(shape=(1, 1, 7, 7), requires_grad=False)
    with runner.local_window(None, gemma, candidate):
        selected = gemma.ALL_ATTENTION_FUNCTIONS['sdpa']
        assert selected(local, query, None, None, mask, scaling=1.) == ('flash local', None)
        assert selected(global_layer, None, None, None, None, scaling=1.) == ('bmm global', None)
        with pytest.raises(ValueError, match='global causal'):
            selected(global_layer, None, None, None, mask, scaling=1.)
    assert loaded == ['small_sft_flash_attention.py', provider]
    assert not gemma.ALL_ATTENTION_FUNCTIONS._local_mapping
