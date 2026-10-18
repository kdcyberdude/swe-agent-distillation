from pathlib import Path

import pytest

import inference_adk_qat_capture_run as capture


def fixture(tmp_path, monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', capture.UUIDS[0])
    requests, source = tmp_path / 'requests.jsonl', tmp_path / 'capture.py'
    requests.write_text('{"prompt_token_ids":[1]}\n')
    source.write_text('capture\n')
    return dict(requests=str(requests), capture_source=str(source), model='/models/original',
        requests_sha256=capture.sha(requests),
        source_sha256={str(source): capture.sha(source)})


@pytest.mark.parametrize('full', [False, True])
def test_capture_uses_one_leased_GPU_immutable_image_and_readonly_inputs(tmp_path, monkeypatch, full):
    spec = fixture(tmp_path, monkeypatch)
    spec['full_attention'] = full
    argv = capture.command(spec, '/alex/gemma_swe_artifacts/capture', 'owned-capture')
    assert argv[argv.index('--gpus') + 1] == 'device=' + capture.UUIDS[0]
    assert argv[argv.index('--network') + 1] == 'none'
    assert argv[argv.index('--memory') + 1] == '24g'
    assert capture.IMAGE in argv
    assert 'PYTHONPATH=/code' in argv
    mounts = [argv[i + 1] for i, value in enumerate(argv) if value == '--mount']
    assert len(mounts) == 4 and sum(mount.endswith(',readonly') for mount in mounts) == 3
    assert argv[-1] == ('--full-attention' if full else '/work/capture')
    assert 'GPU-de4ab831-1ea8-9d1b-1077-336952bb134c' not in str(argv)


@pytest.mark.parametrize('visible', ['', '0', capture.UUIDS[2], ','.join(capture.UUIDS[:2])])
def test_capture_rejects_a_different_or_missing_lease(tmp_path, monkeypatch, visible):
    spec = fixture(tmp_path, monkeypatch)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', visible)
    with pytest.raises(ValueError, match='lease'):
        capture.command(spec, tmp_path, 'capture')


@pytest.mark.parametrize('key', ['requests', 'capture_source'])
def test_capture_rejects_changed_inputs_before_Docker(tmp_path, monkeypatch, key):
    spec = fixture(tmp_path, monkeypatch)
    Path(spec[key]).write_text('changed')
    with pytest.raises(ValueError, match='changed'):
        capture.command(spec, tmp_path, 'capture')
