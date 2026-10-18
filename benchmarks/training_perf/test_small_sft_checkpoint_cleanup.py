"""Deletion must fail before mutation for invalid scope, changed or live inputs."""
import hashlib

import pytest

from benchmarks.training_perf.small_sft_checkpoint_cleanup import RUNS,validate


def fixture(tmp_path):
    path = tmp_path/RUNS[0]/'rank0.training-state.safetensors'
    path.parent.mkdir();path.write_bytes(b'checkpoint')
    entry = dict(run=RUNS[0],name=path.name,bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    return path,entry


def test_exact_planned_file_is_accepted_without_deletion(tmp_path):
    path,entry = fixture(tmp_path)
    assert validate(tmp_path,[entry],set())[0][0]==path
    assert path.read_bytes()==b'checkpoint'


@pytest.mark.parametrize('corruption',['escape','symlink','modified','live','duplicate'])
def test_invalid_or_live_input_is_rejected_before_any_deletion(tmp_path,corruption):
    path,entry = fixture(tmp_path);files=[entry];protected=set()
    if corruption=='escape':entry['run']='../models'
    elif corruption=='symlink':
        other=path.with_name('other');other.write_bytes(path.read_bytes());path.unlink();path.symlink_to(other)
    elif corruption=='modified':path.write_bytes(b'changed')
    elif corruption=='live':protected.add(path.resolve().parent)
    else:files.append(dict(entry))
    with pytest.raises(ValueError):validate(tmp_path,files,protected)
    assert path.exists()
