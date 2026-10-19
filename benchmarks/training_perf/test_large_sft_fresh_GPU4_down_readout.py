from copy import deepcopy
import pytest
from benchmarks.training_perf import large_sft_fresh_GPU4_down_readout as reader


def test_closed_reader_preserves_real_relay_archive_and_original_two_card_deep_checks():
    assert reader.validate_results.__code__ is reader.parent.validate_results.__code__
    assert reader.validate_results.__globals__['model'].validate_plan is reader.closed_validate
    assert reader.closed_validate.__globals__['pilot'].validate_plan is reader.parent.closed_validate
    assert reader.read_model.__globals__['validate_results'] is reader.validate_results
    assert reader.read_pilot.__globals__['read_model'] is reader.read_model
    assert reader.validate_results.__globals__['model'].parent is reader.parent.reader_model.parent


def test_actual_down_geometry_and_warm_capture_provenance_cannot_be_substituted(tmp_path):
    checkpoint=tmp_path/'model';checkpoint.write_bytes(b'checkpoint');stamp=checkpoint.stat()
    rows=[]
    for index,stem in enumerate(sorted(reader.model.STEMS)):
        path=tmp_path/str(index);path.write_bytes(b'BF16-input')
        rows.append(dict(descriptor=dict(stem=stem,path=str(checkpoint),shape=[5376,21504],
            checkpoint_stat=[stamp.st_dev,stamp.st_ino,stamp.st_size,stamp.st_mtime_ns]),path=str(path),sha256=reader.base.sha(path),
            shape=[1024,5376],source_stride=[5376,1],represented_dtype='BF16',finite=True,nonzero=True,frozen_weights_exported=False,
            actual_compute=dict(phase='B',repetition=0,document=0,start=30720,end=31744)))
    assert reader.validate_cases(rows) is rows
    for kind in ('shape','layout','measured','document','stale'):
        bad=deepcopy(rows)
        if kind=='shape':bad[0]['descriptor']['shape']=[21504,5376]
        if kind=='layout':bad[0]['source_stride']=[1,1024]
        if kind=='measured':bad[0]['actual_compute']['repetition']=1
        if kind=='document':bad[0]['actual_compute']['document']=1
        if kind=='stale':bad[0]['sha256']='0'*64
        with pytest.raises(AssertionError):reader.validate_cases(bad)
