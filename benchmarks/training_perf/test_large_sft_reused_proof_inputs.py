import hashlib

import pytest
import torch
from safetensors import safe_open
from safetensors import torch as storage

from benchmarks.training_perf import large_sft_reused_proof_inputs as worker


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def test_exact_input_is_linked_and_new_results_are_saved_normally(tmp_path):
    retained=tmp_path/'retained.safetensors';value=torch.arange(64).to(torch.bfloat16)
    storage.save_file(dict(root=value),str(retained));output=tmp_path/'new';output.mkdir()
    original=storage.save_file;expected=sha(retained)
    with worker.binding(torch,output,{'input.safetensors':dict(path=str(retained),sha256=expected)},sha=sha) as proof:
        storage.save_file(dict(root=value.clone()),str(output/'input.safetensors'))
        storage.save_file(dict(result=value+1),str(output/'new_reference.safetensors'))
    assert storage.save_file is original and (output/'input.safetensors').is_symlink()
    assert not (output/'new_reference.safetensors').is_symlink() and sha(retained)==expected
    assert proof[0]['all_words_checked'] and proof[0]['symlink']


def test_changed_input_is_retained_as_failure_and_never_linked(tmp_path):
    retained=tmp_path/'retained.safetensors';value=torch.ones(64,dtype=torch.bfloat16)
    storage.save_file(dict(root=value),str(retained));output=tmp_path/'new';output.mkdir();before=sha(retained)
    with pytest.raises(AssertionError,match='input changed'):
        with worker.binding(torch,output,{'input.safetensors':dict(path=str(retained),sha256=before)},sha=sha) as proof:
            storage.save_file(dict(root=value+1),str(output/'input.safetensors'))
    assert sha(retained)==before and not (output/'input.safetensors').exists()
    with safe_open(str(output/'unexpected_input.safetensors'),framework='pt',device='cpu') as reader:
        assert torch.equal(reader.get_tensor('root'),value+1)
    assert proof[0]['unexpected_input']
