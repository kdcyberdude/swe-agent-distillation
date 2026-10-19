from types import SimpleNamespace

import pytest
import torch

from benchmarks.training_perf import large_sft_fresh_attention_capture as capture


def tensors(total=13):
    q=(torch.arange(32*total*512).reshape(1,32,total,512)%89).to(torch.bfloat16)
    k=q[:,:4].clone();v=-k;incoming=q.transpose(1,2).contiguous()+1
    return q,k,v,incoming


def record(phase,start,end):return dict(repetition=0,document=2,phase=phase,start=start,end=end)


def complete(case):
    q,k,v,incoming=tensors()
    y=q.transpose(1,2).contiguous();gradients=q.clone(),k.clone(),v.clone()
    for start,end in ((0,8),(8,13)):
        case.forward(record('F',start,end),q[:,:,start:end],k[:,:,start:end],v[:,:,start:end],start,y[:,start:end])
    for start,end in ((8,13),(0,8)):
        case.backward(record('B',start,end),q[:,:,start:end],incoming[:,start:end],start,tuple(x[:,:,start:end] for x in gradients))
    return (q,k,v,incoming),dict(Y=y,gQ=gradients[0],gK=gradients[1],gV=gradients[2])


def test_full_input_words_fixed_sample_positions_and_natural_tail_are_exact():
    case=capture.Capture(torch,13);inputs,outputs=complete(case);values,samples=case.snapshot()
    for name,expected in zip(('Q','K','V','gO'),inputs):assert torch.equal(values[name].view(torch.int16),expected.view(torch.int16))
    selection=dict(positions=case.positions,query_heads=case.query_heads,kv_heads=case.kv_heads)
    for name,value in outputs.items():
        expected=capture.oracle.numeric.select_samples(value,name,selection)
        assert torch.equal(samples[name].view(torch.int16),expected.view(torch.int16))
    assert [(p['phase'],p['start'],p['end']) for p in case.packets]==[('F',0,8),('F',8,13),('B',8,13),('B',0,8)]
    assert case.packets[1]['source_strides']['Q']==list(inputs[0][:,:,8:13].stride())


def test_partial_duplicate_changed_replay_and_nonfinite_capture_cannot_pass():
    case=capture.Capture(torch,13);q,k,v,incoming=tensors()
    with pytest.raises(AssertionError):case.snapshot()
    case.forward(record('F',0,13),q,k,v,0,q.transpose(1,2).contiguous())
    with pytest.raises(AssertionError):case.forward(record('F',0,13),q,k,v,0,q.transpose(1,2).contiguous())
    wrong=q.clone();wrong[0,0,0,0]=-0.
    q[0,0,0,0]=0.
    with pytest.raises(AssertionError,match='Q words differ'):
        case.backward(record('B',0,13),wrong,incoming,0,(q,k,v))
    case=capture.Capture(torch,13);complete(case);case.samples['gQ'][0,0,0]=float('nan')
    with pytest.raises(AssertionError):case.snapshot()


def test_bound_methods_return_original_objects_and_restore_before_measurement():
    class Frame:
        def forward(self,*args):return self.y
        def backward(self,*args):return self.gradients
    def layer_frame(layer):
        class LayerFrame(Frame):
            def begin_backward(self):return layer.index
        return LayerFrame()
    native=Frame.forward,Frame.backward;case=capture.Capture(torch,13);row={}
    value=layer_frame(SimpleNamespace(index=47));q,k,v,incoming=tensors()
    value.y=q.transpose(1,2).contiguous();value.gradients=(q,k,v)
    with case.binding(Frame,lambda:row):
        row.update(record('F',0,13));assert value.forward(q,k,v,0) is value.y
        row.update(record('B',0,13));assert value.backward(q,incoming,0) is value.gradients
        case.snapshot();case.restore()
        assert (Frame.forward,Frame.backward)==native
        row['repetition']=1
        assert value.forward(q,k,v,0) is value.y and len(case.packets)==2
    assert (Frame.forward,Frame.backward)==native and case.bound is None


def test_failure_restores_binding_and_synthetic_inputs_cannot_export_as_actual(tmp_path):
    class Frame:
        def forward(self,*args):raise RuntimeError('original operation failed')
        def backward(self,*args):return None
    before=Frame.forward,Frame.backward;case=capture.Capture(torch,13)
    with pytest.raises(RuntimeError,match='original operation failed'):
        with case.binding(Frame,lambda:None):Frame().forward(None,None,None,0)
    assert (Frame.forward,Frame.backward)==before
    complete(case)
    with pytest.raises(AssertionError):case.export(tmp_path/'not_actual',{})
    assert not (tmp_path/'not_actual').exists()


def test_actual_high_PDS_factory_keeps_the_identified_layer_and_frame_base():
    from types import CodeType
    from benchmarks.training_perf import large_sft_single_bf16_high_frame as high
    from benchmarks.training_perf import large_sft_global_token_stream as stream
    assert high._provider.__globals__['attention'].Frame is stream.Frame
    frame=next(value for value in high._provider.__code__.co_consts if isinstance(value,CodeType) and value.co_name=='Frame')
    method=next(value for value in frame.co_consts if isinstance(value,CodeType) and value.co_name=='begin_backward')
    assert 'layer' in method.co_freevars
