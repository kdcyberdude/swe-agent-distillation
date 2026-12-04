import ast
import inspect
import json
import linecache
from pathlib import Path
from types import FunctionType, ModuleType

import pytest

import small_sft62_row_journal as candidate
from small_sft62_gradient_batch import BLOCK
import small_sft62_all_rms_observed_worker as baseline
import small_sft62_row_journal_observed_worker as observer
import small_sft62_row_journal_aux_worker as auxiliary
import small_sft62_row_journal_counters as counters
import small_sft62_row_journal_cold as cold
import small_sft62_sustained_worker as sustained


def test_only_row_serialization_changes_and_native_math_and_counters_are_literal():
    here = Path(candidate.__file__).parent
    for path in (here / 'sft.py', here / 'research/baseline32k-native-sft-loop-v1.py'):
        original = path.read_text()
        changed = candidate.transform(original)
        inverse = changed
        for before, after in reversed(candidate.EDITS):
            inverse = inverse.replace(after, before, 1)
        assert inverse == original and BLOCK in changed
        assert original.count('energy.snapshot()') == changed.count('energy.snapshot()')
        assert changed.count('_row_journal.finish(args.output, rank, rows)') == 1
        compile(changed, 'row_journal_native', 'exec')


@pytest.mark.parametrize('updates', [2, 17, 162])
def test_every_partial_row_survives_and_early_stop_final_bytes_match(tmp_path, updates):
    journal = candidate.Journal()
    rows = []
    for repetition in range(updates + 1):
        row = dict(repetition=repetition, warmup=repetition == 0,
            gradient_sha256='a' * 64, nested={'energy': [1.25, None], 'unicode': '\u03b4'})
        rows.append(row)
        journal.append(tmp_path, 0, row, rows)
        assert [json.loads(line) for line in (tmp_path / 'rank0.rows.jsonl').read_text().splitlines()] == rows
        if repetition <= 1:
            assert json.loads((tmp_path / 'rank0.json').read_text())['rows'] == rows
    journal.finish(tmp_path, 0, rows)
    assert (tmp_path / 'rank0.json').read_text() == json.dumps({'rank': 0, 'rows': rows}, indent=2) + '\n'
    assert journal.records == updates + 1 and journal.full_writes == 3


def test_incomplete_journal_is_rejected(tmp_path):
    journal = candidate.Journal()
    with pytest.raises(ValueError, match='Every native row'):
        journal.finish(tmp_path, 0, [dict(repetition=0)])


def test_full_observer_inverse_and_RAM_owner_failure_restoration(tmp_path):
    source = Path(observer.__file__).with_name('small_sft_forward_cache_run.py').read_text()
    text = observer.recipe_source(source)
    inverse = text.replace('    import small_sft62_row_journal as row_journal\n', '', 1).replace(
        '    source = row_journal.runner_source(source)\n', '', 1).replace(
        ', _configure_row_journal=row_journal.install_runner', '', 1)
    assert inverse == baseline.recipe_source(source)
    compile(text, 'row_journal_observer', 'exec')
    compile(cold.train_source(), 'row_journal_cold_RAM', 'exec')
    old_source, old_binding = auxiliary.shared.recipe_source, auxiliary.rms.binding
    with pytest.raises(RuntimeError, match='CPU owner failure'):
        with auxiliary.activation():
            assert auxiliary.shared.recipe_source(source) == text
            raise RuntimeError('CPU owner failure')
    assert auxiliary.shared.recipe_source is old_source and auxiliary.rms.binding is old_binding
    controller = counters.configure(build=tmp_path, extension=tmp_path / 'unused.so')
    assert controller.__globals__['_WORKER'].name == 'small_sft62_row_journal_observed_worker.py'
    assert 'time.sleep(15)' in counters.controller_source()


def fixture():
    return Path(__file__).parents[1] / 'results/training_perf/gpu_queue/jobs/small-sft62-all-device-RMS-counter600-20261019-v1/worker/rank0.json'


def test_retained_actual163rows_final_bytes_and_all_telemetry_are_identical(tmp_path):
    original = fixture().read_text()
    rows = json.loads(original)['rows']
    assert len(rows) == 163
    journal = candidate.Journal()
    for i, row in enumerate(rows):
        journal.append(tmp_path, 0, row, rows[:i + 1])
    journal.finish(tmp_path, 0, rows)
    assert (tmp_path / 'rank0.json').read_text() == original
    assert [json.loads(line) for line in (tmp_path / 'rank0.rows.jsonl').read_text().splitlines()] == rows


def test_readout_rejects_a_missing_durable_row(tmp_path):
    rows = json.loads(fixture().read_text())['rows'][:3]
    for rank in range(6):
        journal = candidate.Journal()
        for i, row in enumerate(rows):
            journal.append(tmp_path, rank, row, rows[:i + 1])
        journal.finish(tmp_path, rank, rows)
    assert len(counters.validation_proofs(tmp_path, 2)) == 6
    path = tmp_path / 'rank2.rows.jsonl'
    path.write_text('\n'.join(path.read_text().splitlines()[:-1]) + '\n')
    with pytest.raises(ValueError, match='Complete journal'):
        counters.validation_proofs(tmp_path, 2)


def test_composed_runner_installs_journal_before_observer_copies_load_globals():
    here = Path(candidate.__file__).parent
    outer = observer.recipe_source((here / 'small_sft_forward_cache_run.py').read_text())
    body = next(n for n in ast.parse(outer).body if isinstance(n, ast.If)).body
    scope = dict(path=here / 'research/small_sft_util50_bank12_run.py',
        row_journal=candidate, _install_sustained=sustained.install_sustained)
    for node in body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'source' for t in node.targets):
            exec(compile(ast.Module(body=[node], type_ignores=[]), '<actual outer composition>', 'exec'), scope)
    inner = scope['source'].splitlines()
    index = inner.index('    runner.load = selected')
    assert inner[index + 1:index + 3] == ['    _configure_row_journal(runner)', '    _configure_sustained(runner)']
    original = (here / 'sft.py').read_text()
    node = next(n for n in ast.parse(original).body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    text = ast.get_source_segment(original, node) + '\n'
    filename = '<journal native main>'
    linecache.cache[filename] = (len(text), None, text.splitlines(True), filename)
    native = ModuleType('journal_native');exec(compile(text, filename, 'exec'), vars(native))
    runner = ModuleType('journal_runner');runner.Path = Path
    runner.load = lambda *args: native
    exec('def main(): return load(Path("sft.py"), "native")', vars(runner))
    def copy_globals(owner):
        owner.main = FunctionType(owner.main.__code__, dict(owner.main.__globals__))
    exec('\n'.join(line[4:] for line in inner[index:index + 3]), dict(
        runner=runner, selected=runner.load, _configure_row_journal=candidate.install_runner,
        _configure_sustained=copy_globals))
    loaded = runner.main()
    assert isinstance(loaded.main.__globals__['_row_journal'], candidate.Journal)
    assert BLOCK in inspect.getsource(loaded.main)
