import io
import json

import pytest

from benchmarks.training_perf import large_sft_trace_stream as worker


def test_chunk_boundaries_and_quoted_brackets_are_not_array_delimiters():
    rows=[{'name':'operator],"quoted"\nnext'},{'cat':'kernel','name':'gpu'}]
    source=json.dumps(dict(deviceProperties=[],traceEvents=rows,after=True))
    parsed=list(worker.events(io.StringIO(source),64))
    assert parsed[0]==('header',{'deviceProperties':[],'traceEvents':[]})
    assert [row for kind,row in parsed[1:]]==rows


@pytest.mark.parametrize('source',('{"traceEvents":[{"name":"unfinished', '{"traceEvents":[{}'))
def test_incomplete_event_or_array_rejects(source):
    with pytest.raises(AssertionError,match='Incomplete'):list(worker.events(io.StringIO(source),32))


def test_reader_retains_native_cpu_correlation_and_all_gpu_activity(tmp_path):
    rows=[dict(cat=cat,name=name) for cat,name in (
        ('user_annotation','SFT_Marlin[label]'),('gpu_user_annotation','SFT_Marlin[label]'),
        ('cpu_op','_C::marlin_gemm'),('cpu_op','aten::empty'),('cuda_runtime','cudaLaunchKernel'),
        ('cuda_driver','cuLaunchKernel'),('ac2g','flow'),('kernel','gpu'),('gpu_memcpy','copy'),('gpu_memset','zero'))]
    path=tmp_path/'trace.json';path.write_text(json.dumps(dict(deviceProperties=[{'id':3}],traceEvents=rows)))
    raw,stats=worker.read(path)
    assert raw['deviceProperties']==[{'id':3}]
    assert raw['traceEvents']==[rows[i] for i in (0,2,7,8,9)]
    assert stats['records_scanned']==10 and stats['records_retained']==5
