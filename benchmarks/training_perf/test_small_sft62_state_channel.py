"""Actual descriptor transfer/lifetime and matched seed source composition on CPU."""
import hashlib
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import small_sft62_state_channel as channel
import small_sft62_pair_worker as producer
import small_sft_run as original_runner
from small_sft62_ram_quality import ram_endpoint
from test_small_sft62_ram_quality import state


def test_descriptor_survives_sender_and_never_creates_disk_model(tmp_path):
    tensors, metadata, _ = state(tmp_path)
    receiver = channel.Receiver()
    failures = []
    def send():
        try:
            channel.send_state(tensors, metadata, receiver.path, receiver.token)
        except Exception as error:
            failures.append(error)
    thread = threading.Thread(target=send)
    thread.start()
    try:
        received = None
        for _ in range(10):
            received = receiver.receive(os.getpid())
            if received is not None:
                break
        assert received is not None
        descriptor, record = received
        try:
            thread.join(2)
            assert not thread.is_alive() and not failures
            endpoint = ram_endpoint(descriptor, metadata)
            assert endpoint[0] == 'candidate'
            assert hashlib.sha256(endpoint[1].read_bytes()).hexdigest() == record['state_sha256']
            assert hashlib.sha256(metadata.read_bytes()).hexdigest() == record['metadata_sha256']
        finally:
            os.close(descriptor)
    finally:
        receiver.close()
        thread.join(2)
    assert not receiver.path.exists() and not list(tmp_path.glob('*.safetensors'))
    assert not torch.cuda.is_initialized()


@pytest.mark.parametrize('wrong', ('token', 'pid'))
def test_wrong_producer_is_rejected(tmp_path, wrong):
    tensors, metadata, _ = state(tmp_path)
    receiver = channel.Receiver()
    errors = []
    def send():
        try:
            channel.send_state(tensors, metadata, receiver.path, receiver.token if wrong == 'pid' else 'wrong')
        except (RuntimeError, ConnectionResetError) as error:
            errors.append(error)
    thread = threading.Thread(target=send)
    thread.start()
    try:
        with pytest.raises(ValueError, match='owned rank2'):
            for _ in range(10):
                if receiver.receive(os.getpid() if wrong == 'token' else os.getpid()+1) is not None:
                    raise AssertionError('Invalid producer accepted')
    finally:
        receiver.close()
        thread.join(2)
    assert not thread.is_alive() and len(errors) == 1


def main():
    torch.manual_seed(7)


@pytest.mark.parametrize('seed', (7, 11))
def test_only_the_original_initialization_seed_changes(monkeypatch, seed):
    calls = []
    monkeypatch.setattr(torch, 'manual_seed', calls.append)
    runner = SimpleNamespace(main=original_runner.main)
    producer.configure(runner, seed)
    select = runner.main.__globals__['_select_native_seed']
    original_code = main.__code__
    module = SimpleNamespace(main=main)
    selected = select(module)
    selected.main()
    assert calls == [seed] and main.__code__ is original_code
    assert not torch.cuda.is_initialized()
