import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

import inference_adk_qat_attention_probe as launcher


@pytest.mark.parametrize('free_gib,allowed', [(21, True), (19, False)])
def test_fresh_work_path_checks_existing_artifact_filesystem_before_launch(monkeypatch, tmp_path, free_gib, allowed):
    spec = tmp_path / 'spec.json'
    spec.write_text(json.dumps(dict(work='/alex/gemma_swe_artifacts/not-created/nested/work')))
    seen = []
    def disk_usage(path):
        if str(path) != '/alex/gemma_swe_artifacts':
            raise FileNotFoundError(path)
        return SimpleNamespace(free=free_gib * 2**30)
    monkeypatch.setattr('shutil.disk_usage', disk_usage)
    monkeypatch.setattr(launcher, 'run', lambda *args, **kwargs: seen.append((args, kwargs)))
    monkeypatch.setattr(sys, 'argv', ['probe', '--spec', str(spec), '--output', str(tmp_path / 'output')])
    source = Path(__file__).with_name('inference_adk_qat_bf16_graph_probe.py')
    if allowed:
        runpy.run_path(str(source), run_name='__main__')
        assert len(seen) == 1 and seen[0][1] == dict(projection=True, worker_script=source.name)
    else:
        with pytest.raises(AssertionError):
            runpy.run_path(str(source), run_name='__main__')
        assert seen == []
    assert not (tmp_path / 'output').exists()
