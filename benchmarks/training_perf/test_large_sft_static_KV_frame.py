import inspect
import textwrap
from types import SimpleNamespace,FunctionType

import pytest
import torch

from benchmarks.training_perf import large_sft_static_KV_frame as module


def test_constructor_changes_only_KV_storage_and_preserves_pending_and_cursors():
    replacement='    self.k,self.v=_alias_KV(self,torch,total,device)\n'
    assert module.constructor_source().replace(replacement,module.padded.BEFORE,1)==textwrap.dedent(inspect.getsource(module.original.__init__))
    values=(object(),object());site=SimpleNamespace(values=lambda *args:values)
    frame=module.frame_class(site,0)(None,129,'cpu','forward','backward')
    assert (frame.k,frame.v)==values and frame.pending is None and frame.backward_cursor is None
    assert frame.forward_cursor.total==129 and frame.forward_operation=='forward'


def test_export_views_do_not_initialize_shared_pages_and_pending_is_independent(monkeypatch):
    monkeypatch.setattr(module.alias,'TOTALS',(129,129,129))
    storage=torch.empty((8,32768,512),dtype=torch.int16)
    storage[:,:129].fill_(123)
    api=SimpleNamespace(bfloat16=torch.bfloat16,device=lambda *args:torch.device('cpu'),
        cuda=SimpleNamespace(current_device=lambda:0))
    site=object.__new__(module.Site);site.torch=api
    site.pages=SimpleNamespace(tensor=lambda torch,document:storage)
    frame=SimpleNamespace()
    k,v=site.values(frame,api,129,torch.device('cpu'),1)
    assert k.shape==v.shape==(1,4,129,512)
    assert k.stride()==v.stride()==(4*32768*512,32768*512,512,1)
    assert k.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()==storage.data_ptr()
    assert v.data_ptr()-k.data_ptr()==4*module.alias.HEAD
    assert bool((k.view(torch.int16)==123).all() and (v.view(torch.int16)==123).all())
    pending=torch.zeros_like(k,dtype=torch.float32)
    assert pending.is_contiguous() and pending.numel()==4*129*512
    assert pending.untyped_storage().data_ptr()!=storage.data_ptr()
    assert frame.alias_site is site and frame.alias_document==1
    with pytest.raises(AssertionError):site.values(frame,api,128,torch.device('cpu'),1)


def test_lifetime_hooks_order_waits_before_write_and_retirement_after_last_read(monkeypatch):
    calls=[];stream=object();done=SimpleNamespace(record=lambda actual:calls.append(('event',actual)))
    ledger=SimpleNamespace(write=lambda *args:calls.append(('acquire',args)),
        begin_backward=lambda doc:calls.append(('begin',doc)),read=lambda *args:calls.append(('read',args)),
        retire=lambda *args:calls.append(('retire',args)),finish=lambda doc:calls.append(('finish',doc)))
    site=SimpleNamespace(ledger=ledger)
    cls=module.frame_class(site,0);frame=object.__new__(cls)
    frame.alias_site=site;frame.alias_document=0;frame.device='device'
    frame.torch=SimpleNamespace(cuda=SimpleNamespace(current_stream=lambda device:stream,Event=lambda:done))
    monkeypatch.setattr(module.original,'forward',lambda *args:(calls.append(('copy_and_forward',)),17)[1])
    monkeypatch.setattr(module.original,'begin_backward',lambda *args:calls.append(('allocate_FP32',)))
    monkeypatch.setattr(module.original,'backward',lambda *args:(calls.append(('backward_kernels',)),19)[1])
    q=SimpleNamespace(shape=(1,32,1024,512))
    assert frame.forward(q,None,None,0)==17
    frame.begin_backward()
    assert frame.backward(q,None,0)==19
    assert [call[0] for call in calls]==['acquire','copy_and_forward','begin','allocate_FP32',
        'read','backward_kernels','event','retire','finish']
    assert calls[0][1]==(0,0,1024,stream) and calls[7][1]==(0,0,1024,done)
    calls.clear()
    def failure(*args):raise RuntimeError('kernel enqueue failed')
    monkeypatch.setattr(module.original,'backward',failure)
    with pytest.raises(RuntimeError):frame.backward(q,None,0)
    assert [call[0] for call in calls]==['read']


def test_views_release_only_after_both_cursors_and_owner_close():
    site=SimpleNamespace(ledger=SimpleNamespace(mode=['backward']*3))
    frame=object.__new__(module.frame_class(site,0));frame.alias_site=site;frame.alias_document=0
    frame.forward_cursor=module.original.__init__.__globals__['Cursor'](1024)
    frame.backward_cursor=module.original.__init__.__globals__['Cursor'](1024,True)
    frame.k=object();frame.v=object()
    with pytest.raises(AssertionError):frame.release_alias_views()
    frame.forward_cursor.position=1024;frame.backward_cursor.position=0
    with pytest.raises(AssertionError):frame.release_alias_views()
    assert frame.k is not None and frame.v is not None
    site.ledger.mode[0]='closed';frame.release_alias_views()
    assert frame.k is None and frame.v is None


def test_provider_keeps_independent_full_control_and_alias_frame(monkeypatch):
    def provider(layer,torch,total,device):return 'unused',attention.Frame
    monkeypatch.setattr(module.high,'_provider',FunctionType(provider.__code__,{},'provider'))
    monkeypatch.setattr(module.high.single,'create',lambda torch,enabled:('full_control',torch,enabled))
    layer=SimpleNamespace(alias_site=object(),alias_document=2)
    control,frame=module.provider(layer,'torch',32212,'device')
    assert control==('full_control','torch',True) and issubclass(frame,module.original)
