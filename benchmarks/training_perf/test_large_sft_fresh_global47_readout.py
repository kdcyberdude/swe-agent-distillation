import pytest
import torch
from safetensors.torch import save_file

from benchmarks.training_perf import large_sft_fresh_global47_readout as audit


def test_payload_equality_ignores_file_headers_but_requires_every_tensor_bit(tmp_path):
    left=tmp_path/'left.safetensors';right=tmp_path/'right.safetensors'
    values=dict(incoming=torch.tensor([0.,1.,2.],dtype=torch.bfloat16))
    save_file(values,str(left),metadata=dict(label='control'))
    save_file(values,str(right),metadata=dict(label='candidate'))
    assert audit.payloads_exact(left,right)==1
    values['incoming'][0]=-0.
    save_file(values,str(right))
    with pytest.raises(AssertionError,match='bytes differ'):audit.payloads_exact(left,right)


def test_existing_deep_reader_gets_real_changed_cache_geometry():
    assert audit.validate_results.__code__ is audit.parent.validate_results.__code__
    runtime=audit.validate_results.__globals__['model']
    assert runtime.validate_plan.__code__ is audit.model.validate_plan.__code__
    assert runtime.validate_plan.__globals__['validate_actual'].__globals__['_archived_sources'] is audit.archived_sources
    assert runtime.parent.wire.POLICY==audit.parent.model.parent.wire.POLICY
    assert audit.validate_results.__globals__['legacy'].GPU_MLP==audit.model.GPU_MLP
    assert audit.validate_results.__globals__['legacy'].schedule.GPU_MLP==audit.model.GPU_MLP
    assert audit.read_model.__globals__['validate_results'] is audit.validate_results


def test_closed_audit_uses_immutable_launch_sources_and_rejects_corruption(tmp_path):
    import json
    sources=tmp_path/'sources';sources.mkdir();snapshot=sources/'temporary';snapshot.write_text('original source')
    digest=audit.base.sha(snapshot);snapshot=snapshot.rename(sources/digest)
    job=dict(source_sha256={'changed_current_file.py':digest})
    (tmp_path/'job.json').write_text(json.dumps(job))
    (tmp_path/'launch.json').write_text(json.dumps(dict(job_sha256=audit.base.sha(tmp_path/'job.json'),source_sha256=job['source_sha256'])))
    (tmp_path/'receipt.json').write_text(json.dumps(dict(exit_code=0,reason='completed',timed_out=False)))
    plan=dict(queue_directory=str(tmp_path),source_sha256=job['source_sha256'])
    audit.archived_sources(plan)
    snapshot.write_text('corrupted source')
    with pytest.raises(AssertionError):audit.archived_sources(plan)
