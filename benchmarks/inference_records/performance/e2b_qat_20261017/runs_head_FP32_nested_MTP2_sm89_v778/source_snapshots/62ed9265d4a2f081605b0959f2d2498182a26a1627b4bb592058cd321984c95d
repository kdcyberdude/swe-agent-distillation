import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace as NS

import pytest


@pytest.fixture
def storage(tmp_path, monkeypatch):
    class Original:
        def __init__(self, path):
            self._work_log = path.open('w', buffering=1)
            self._work_log.write(json.dumps(dict(type='metadata', rank=0, original=True))+'\n')
    monkeypatch.setitem(sys.modules, 'inference_adk_qat_scheduler', NS(ObservedScheduler=Original))
    path = Path(__file__).with_name('inference_adk_qat_mmap_scheduler.py')
    spec = importlib.util.spec_from_file_location('fixture_mmap_scheduler', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_header_and_every_record_survive_padding_and_large_messages(storage, tmp_path):
    path = tmp_path/'rank0.jsonl'
    path.write_text(json.dumps(dict(type='metadata', rank=0, original=True))+'\n')
    log = storage.MmapJSONL(path, capacity=8192)
    records = [dict(type='step', start_ns=10, end_ns=20, payload='α'*700),
               dict(type='step', start_ns=21, end_ns=22, queries=7)]
    size = path.stat().st_size
    for record in records:
        text = json.dumps(record)+'\n'
        assert log.write(text) == len(text)
        assert path.stat().st_size == size
    log.close()
    observed = [json.loads(line) for line in path.read_text().splitlines()]
    assert observed[0]['original'] and observed[0]['rank'] == 0
    assert observed[1:3] == records
    assert all(row['start_ns'] == row['end_ns'] == 0 for row in observed[3:])


def test_existing_six_rank_reader_counts_only_original_useful_records(storage, tmp_path):
    from inference_adk_qat_readout import step_work
    directory = tmp_path/'step_work'
    directory.mkdir()
    for rank in range(6):
        path = directory/f'rank{rank}.jsonl'
        path.write_text(json.dumps(dict(type='metadata', rank=rank, ledger={'same': True},
                                       source_sha256='unchanged-observer'))+'\n')
        log = storage.MmapJSONL(path, capacity=4096)
        log.write(json.dumps(dict(type='step', start_ns=11_000_000_000, end_ns=12_000_000_000,
            invalid_requests=[], useful_matrix_flops=1234, uncached_prefill_tokens=2, sampled_tokens=3))+'\n')
        log.close()
    result = step_work(tmp_path, 10, 130)
    assert result['valid'] and result['lower_pct'] == result['upper_pct']
    assert result['sampled_tokens_per_wall_second'] == 18/120
    assert result['uncached_prefill_tokens_per_wall_second'] == 12/120


def test_kernel_shared_records_survive_sigkill_without_close_or_flush(storage, tmp_path):
    path = tmp_path/'rank0.jsonl'
    path.write_text('{"type":"metadata","rank":0}\n')
    read_fd, write_fd = os.pipe()
    pid = os.fork()
    if pid == 0:
        os.close(read_fd)
        log = storage.MmapJSONL(path, capacity=4096)
        log.write('{"type":"step","start_ns":1,"end_ns":2,"queries":19}\n')
        os.write(write_fd, b'1')
        os.kill(os.getpid(), signal.SIGKILL)
    os.close(write_fd)
    assert os.read(read_fd, 1) == b'1'
    os.close(read_fd)
    _, status = os.waitpid(pid, 0)
    assert os.WIFSIGNALED(status) and os.WTERMSIG(status) == signal.SIGKILL
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[1]['queries'] == 19


def test_exhaustion_preserves_all_prior_records_and_fails_visibly(storage, tmp_path):
    path = tmp_path/'rank0.jsonl'
    path.write_text('{"type":"metadata","rank":0}\n')
    log = storage.MmapJSONL(path, capacity=512)
    log.write('{"type":"step","start_ns":1,"end_ns":2}\n')
    original = path.read_bytes()
    with pytest.raises(RuntimeError, match='exhausted'):
        log.write('{"type":"step","start_ns":3,"end_ns":4}\n')
    assert path.read_bytes() == original
    log.close()


@pytest.mark.parametrize('text', ['partial', '{}\n{}\n'])
def test_rejects_incomplete_or_multiple_records(storage, tmp_path, text):
    path = tmp_path/'rank0.jsonl'
    path.write_text('{"type":"metadata","rank":0}\n')
    log = storage.MmapJSONL(path, capacity=512)
    with pytest.raises(ValueError):
        log.write(text)
    log.close()
