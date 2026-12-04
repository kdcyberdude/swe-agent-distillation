from contextlib import contextmanager
import inspect
from pathlib import Path
import sys

import pytest

import small_sft62_residual_aux_worker as worker
import small_sft62_residual_pair as pair


def test_exact_pair_command_retains_all_original_controls():
    source = pair.train_source()
    assert source.replace("str(HERE/'small_sft62_residual_aux_worker.py'), '--task', 'pair'",
        "str(HERE/'small_sft62_pair_worker.py')", 1) == inspect.getsource(pair.parent.train)
    compile(source, 'original-pair-with-selected-producer', 'exec')


@pytest.mark.parametrize('task,mode,enters', [('pair','native',False), ('pair','current',True), ('verify',None,True)])
def test_actual_selection_and_exception_safe_restoration(monkeypatch, tmp_path, task, mode, enters):
    @contextmanager
    def binding(*args, **kwargs):
        state = dict(restored=False, enabled=True)
        try:
            yield state
        finally:
            state['restored'] = True
    monkeypatch.setattr(worker.rms, 'binding', binding)
    original = worker.shared.recipe_source
    argv = ['worker', '--task', task, '--output', str(tmp_path)]
    if mode is not None:
        argv += ['--mode', mode, '--seed', '11']
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setenv('LOCAL_RANK', '2')
    def run(path, run_name):
        assert Path(path).name == ('small_sft62_pair_worker.py' if task == 'pair' else 'small_sft62_verify_worker.py')
        assert '--task' not in sys.argv and run_name == '__main__'
        if enters:
            assert worker.shared.recipe_source is worker.recipe.recipe_source
            with worker.rms.binding():
                pass
    monkeypatch.setattr(worker.runpy, 'run_path', run)
    worker.main()
    assert worker.shared.recipe_source is original and worker.rms.binding is binding
    import json
    receipt = json.loads((tmp_path/'rank2.residual-rms.json').read_text())
    assert len(receipt['bindings']) == int(enters) and receipt['owner_restored']
    with pytest.raises(LookupError):
        with worker.activation():
            raise LookupError('Failure unwinds recipe')
    assert worker.shared.recipe_source is original and worker.rms.binding is binding
