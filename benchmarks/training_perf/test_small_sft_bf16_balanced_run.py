"""The public CLI must remain executable and route to its selected provider."""
from pathlib import Path
import runpy


def test_public_entrypoint_executes_selected_runtime(monkeypatch):
    calls=[]
    original=runpy.run_path
    monkeypatch.setattr(runpy,'run_path',lambda path,run_name:calls.append((Path(path),run_name)))
    original(str(Path(__file__).with_name('small_sft_bf16_balanced_run.py')),run_name='__main__')
    assert len(calls)==1
    target,name=calls[0]
    assert target.is_file() and target.name=='small_sft_util50_head_run.py' and name=='__main__'
    compile(target.read_text(),str(target),'exec')
