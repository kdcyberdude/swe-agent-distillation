"""Original observation and RAM-only quality controls survive all-six selection."""
from contextlib import contextmanager
import inspect
import json
from pathlib import Path
import sys

import pytest

import small_sft62_all_rms_observed_worker as worker
import small_sft62_all_rms_sustained as controller
import small_sft62_all_rms_observed_bracket as bracket
import small_sft62_all_rms_aux_worker as auxiliary
import small_sft62_all_rms_pair as pair
import small_sft62_sustained_worker as native


def test_only_all_six_binding_added_to_original_observer():
    text = Path(__file__).with_name('small_sft_forward_cache_run.py').read_text()
    changed = worker.recipe_source(text)
    restored = changed.replace('    import small_sft62_all_rms_binding as _residual_rms\n','',1)
    restored = restored.replace("_residual_rms.binding(torch, gemma, rank=int(os.environ['LOCAL_RANK'])) as _residual_state, ",'',1)
    assert restored == native.recipe_source(text)
    assert controller.source().replace('small_sft62_all_rms_observed_worker.py','small_sft62_sustained_worker.py') == inspect.getsource(controller.original.main)
    compile(bracket.source(),'all-six-observed-bracket','exec')
    assert 'min(savings) > max(.037289,drift)' in bracket.source()


def test_original_two_seed_pair_command():
    assert pair.train_source().replace("str(HERE/'small_sft62_all_rms_aux_worker.py'), '--task', 'pair'",
        "str(HERE/'small_sft62_pair_worker.py')",1) == inspect.getsource(pair.original.train)


@pytest.mark.parametrize('task,mode,enters',[('verify',None,True),('pair','native',False),('pair','current',True)])
def test_actual_native_vs_current_selection_and_restore(monkeypatch,tmp_path,task,mode,enters):
    @contextmanager
    def binding(*args,**kwargs):
        state = dict(enabled=True,restored=False)
        try:
            yield state
        finally:
            state['restored'] = True
    monkeypatch.setattr(auxiliary.rms,'binding',binding)
    original = auxiliary.shared.recipe_source
    command = ['worker','--task',task,'--output',str(tmp_path)]
    if mode:
        command += ['--mode',mode,'--seed','11']
    monkeypatch.setattr(sys,'argv',command)
    monkeypatch.setenv('LOCAL_RANK','0')
    def run(path,run_name):
        assert Path(path).name == ('small_sft62_verify_worker.py' if task == 'verify' else 'small_sft62_pair_worker.py')
        assert '--task' not in sys.argv and run_name == '__main__'
        if enters:
            with auxiliary.rms.binding():
                pass
    monkeypatch.setattr(auxiliary.runpy,'run_path',run)
    auxiliary.main()
    assert auxiliary.shared.recipe_source is original and auxiliary.rms.binding is binding
    proof = json.loads((tmp_path/'rank0.residual-rms.json').read_text())
    assert len(proof['bindings']) == int(enters) and proof['owner_restored']
    with pytest.raises(LookupError):
        with auxiliary.activation():
            raise LookupError('partial')
    assert auxiliary.shared.recipe_source is original and auxiliary.rms.binding is binding
