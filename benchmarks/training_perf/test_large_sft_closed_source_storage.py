import hashlib
import json
import sys

import pytest

from benchmarks.training_perf import large_sft_closed_source_storage as worker


def setup(tmp_path,monkeypatch,corrupt=False):
    q=tmp_path/'queue';payload=b'checkpoint input bytes'*60000;digest=hashlib.sha256(payload).hexdigest()
    def write(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))
    for label,code in (('control',0),('candidate',1)):
        d=q/'jobs'/label
        write(d/'receipt.json',dict(label=label,exit_code=code))
        write(d/'launch.json',dict(pid=99999999,command=['not a live worker']))
        write(d/'job.json',dict(source_sha256={'retained_input':digest}))
        p=d/'sources'/digest;p.parent.mkdir();p.write_bytes(b'x'*len(payload) if corrupt and label=='candidate' else payload)
    monkeypatch.setattr(worker,'Q',q);monkeypatch.setattr(worker,'CANONICAL','control');monkeypatch.setattr(worker,'LABELS',('candidate',))
    monkeypatch.setattr(worker.resource,'setrlimit',lambda *_:None)
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','');output=tmp_path/'worker'
    monkeypatch.setattr(sys,'argv',['cleanup','--output',str(output)])
    return q/'jobs/control/sources'/digest,q/'jobs/candidate/sources'/digest,output,payload


def test_identical_inputs_keep_both_paths_and_exact_bytes_with_one_physical_copy(tmp_path,monkeypatch):
    control,candidate,output,payload=setup(tmp_path,monkeypatch)
    assert control.stat().st_ino!=candidate.stat().st_ino
    worker.main();result=json.loads((output/'result.json').read_text())
    assert result['complete'] and result['verified_large_duplicate_files_replaced']==1
    assert result['reclaimed_allocated_bytes']>0
    assert control.stat().st_ino==candidate.stat().st_ino and control.read_bytes()==candidate.read_bytes()==payload
    journal=[json.loads(line) for line in (output/'verified_hardlink_replacements.jsonl').read_text().splitlines()]
    assert [row['kind'] for row in journal]==['intent','completed']


def test_corrupt_claimed_snapshot_is_preserved_without_replacement(tmp_path,monkeypatch):
    control,candidate,output,payload=setup(tmp_path,monkeypatch,corrupt=True);before=candidate.stat().st_ino
    with pytest.raises(RuntimeError):worker.main()
    result=json.loads((output/'result.json').read_text())
    assert not result['complete'] and result['verified_large_duplicate_files_replaced']==0
    assert candidate.stat().st_ino==before and candidate.read_bytes()==b'x'*len(payload)
    assert control.read_bytes()==payload and control.stat().st_ino!=candidate.stat().st_ino


def test_expired_cleanup_budget_leaves_snapshot_paths_and_bytes_unchanged(tmp_path,monkeypatch):
    control,candidate,output,payload=setup(tmp_path,monkeypatch);before=candidate.stat().st_ino
    readings=iter((0,156,157));monkeypatch.setattr(worker.time,'monotonic',lambda:next(readings))
    with pytest.raises(RuntimeError):worker.main()
    assert candidate.stat().st_ino==before and candidate.read_bytes()==control.read_bytes()==payload
