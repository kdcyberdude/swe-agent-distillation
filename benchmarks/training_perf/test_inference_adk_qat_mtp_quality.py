import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest

import inference_adk_qat_mtp_adk as mtp
import inference_adk_qat_quality as quality
import inference_adk_qat_run as runner


@pytest.mark.parametrize('failure', [None, 'mtp', 'corpus'])
def test_all_mtp_and_full_corpus_checks_precede_launch_and_preserve_campaign(monkeypatch, tmp_path, failure):
    spec = dict(quality={'mode': 'candidate', 'requests': 'full-frozen-corpus'}, preserved='candidate')
    path = tmp_path / 'spec.json'
    path.write_text(json.dumps(spec))
    events = []
    def validate(value, *, draft_tokens):
        assert value == spec and draft_tokens == 4
        events.append('mtp')
        if failure == 'mtp':
            raise ValueError('MTP input changed')
    def corpus(value):
        assert value == spec['quality']
        events.append('corpus')
        if failure == 'corpus':
            raise ValueError('Corpus changed')
    def campaign(value, config, directory):
        assert value == spec and config == {'native': True} and directory == tmp_path
        events.append('campaign')
        return 'original result'
    def run(args, *, functional_campaign):
        assert args.spec == path
        events.append('launch')
        assert functional_campaign({'native': True}, tmp_path) == 'original result'
    monkeypatch.setattr(mtp, 'validate_inputs', validate)
    monkeypatch.setattr(quality, 'inputs', corpus)
    monkeypatch.setattr(quality, 'campaign', campaign)
    monkeypatch.setattr(runner, 'run', run)
    monkeypatch.setattr('shutil.disk_usage', lambda _: SimpleNamespace(free=25 * 2**30))
    monkeypatch.setattr(sys, 'argv', ['quality', '--spec', str(path), '--output', str(tmp_path / 'out')])
    source = Path(__file__).with_name('inference_adk_qat_mtp_quality.py')
    if failure:
        with pytest.raises(ValueError, match='changed'):
            runpy.run_path(str(source), run_name='__main__')
        assert events == (['mtp'] if failure == 'mtp' else ['mtp', 'corpus'])
    else:
        runpy.run_path(str(source), run_name='__main__')
        assert events == ['mtp', 'corpus', 'launch', 'campaign']
