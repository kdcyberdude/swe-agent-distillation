import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import inference_adk_qat_prefill_reuse as prefill
from inference_adk_qat_query5_segments import transform,wrap

NATIVE=Path(__file__).parents[1]/'inference_records/performance/e2b_qat_20261017/preparation/query5_3D_source_v327/installed_attention.py'


def test_actual_host_keeps_native_fallbacks_and_all_original_buffer_guards():
    tree=transform(prefill.host_source(NATIVE.read_text()))
    tile=next(n for n in tree.body[0].body if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='TILE_SIZE_DECODE')
    assert isinstance(tile.value,ast.IfExp) and ast.unparse(tile.value.body)=='32'
    assignment=next(n for n in ast.walk(tree) if isinstance(n,ast.Assign)
        and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='use_3d')
    expression=compile(ast.Expression(assignment.value),'<3D-selection>','eval')
    base=dict(seq_threshold_3D=128,num_par_softmax_segments=2,softmax_segm_output=object(),
        softmax_segm_max=object(),softmax_segm_expsum=object(),num_seqs=80,is_batch_invariant=False)
    for count in (1,2,3,4,5,17,64,8192):
        for head,window in ((512,(-1,-1)),(256,(-1,-1)),(512,(511,0))):
            data=base|dict(max_seqlen_q=count,head_size=head,window_size=window)
            assert eval(expression,data)==(count==1 or (count==5 and head==512 and window==(-1,-1)))
    eligible=base|dict(max_seqlen_q=5,head_size=512,window_size=(-1,-1))
    for change in (dict(num_seqs=129),dict(is_batch_invariant=True),dict(softmax_segm_max=None)):
        assert not eval(expression,eligible|change)


def tensor(shape,dtype='torch.bfloat16'):
    count=1
    for n in shape:count*=n
    return NS(shape=shape,dtype=dtype,numel=lambda:count)


def inputs():
    return dict(q=tensor((640,8,512)),k=tensor((1000,16,1,512)),v=tensor((1000,16,1,512)),
        max_seqlen_q=5,window_size=(-1,-1),num_par_softmax_segments=16,
        softmax_segm_output=tensor((128,8,16,512),'torch.float32'),
        softmax_segm_max=tensor((128,8,16),'torch.float32'),
        softmax_segm_expsum=tensor((128,8,16),'torch.float32'))


def test_two_segments_fit_original_128_request_buffers_and_forward_inputs():
    sentinel=object();seen=[]
    call=wrap(lambda **kw:seen.append(kw) or sentinel)
    original=inputs()
    assert call(**original) is sentinel
    assert original['num_par_softmax_segments']==16
    assert seen[0]==original|dict(num_par_softmax_segments=2)
    fallback=original|dict(max_seqlen_q=4)
    call(**fallback)
    assert seen[-1]==fallback


def test_small_or_changed_precision_buffers_are_rejected_before_launch():
    call=wrap(lambda **kw:pytest.fail('Must not launch'))
    for change in (dict(softmax_segm_max=tensor((1,),'torch.float32')),
                   dict(softmax_segm_output=tensor((128,8,16,512),'torch.bfloat16')),
                   dict(softmax_segm_expsum=None)):
        with pytest.raises(ValueError,match='segment'):
            call(**(inputs()|change))


def test_source_drift_is_rejected_without_importing_gpu_libraries():
    with pytest.raises(ValueError,match='source changed'):
        prefill.host_source(NATIVE.read_text()+'\n')
