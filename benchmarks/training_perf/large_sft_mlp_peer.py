"""Move complete frozen MLP tiles to an existing paired GPU communicator.

Each document keeps its own forward and input gradient. The helper evaluates
only frozen operations; no parameter gradient or loss reduction moves with it.
Cross-architecture arithmetic still needs numerical and model admission.
"""
from contextlib import contextmanager
from types import MethodType

REPORTS = []
FAILED_STATES = []
ROWS = 6144
TILE = 1024


def interval(tokens):
    end = tokens // TILE * TILE
    assert end > ROWS
    return end-ROWS,end


def build(torch):
    class Sender(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,state,original,recompute):
            result,frame = state.sender_forward(x,original,recompute)
            if recompute:ctx.state,ctx.frame = state,frame
            return result

        @staticmethod
        def backward(ctx,incoming):
            assert not torch.is_grad_enabled(), 'First-order frozen MLP only'
            return ctx.state.sender_backward(ctx.frame,incoming),None,None,None

    class Anchor(torch.autograd.Function):
        @staticmethod
        def forward(ctx,value,state,frame):
            ctx.state,ctx.frame = state,frame
            return value

        @staticmethod
        def backward(ctx,incoming):
            assert not torch.is_grad_enabled(), 'First-order frozen MLP only'
            ctx.state.helper_backward(ctx.frame)
            return incoming,None,None

    class State:
        def __init__(self,*,rank,peer,sender,group,tokens,peer_tokens,dist=None,cuda=None):
            self.rank,self.peer,self.sender,self.group = rank,peer,sender,group
            self.tokens,self.peer_tokens = tokens,peer_tokens
            self.dist = torch.distributed if dist is None else dist
            self.cuda = torch.cuda if cuda is None else cuda
            self.retired,self.active = [],None
            self.stats = dict(rank=rank,peer=peer,sender=sender,forward_calls=0,
                replay_calls=0,backward_calls=0,transport_bytes=0,completed_frames=0,
                closed=False,failed=False,rows=ROWS,tile=TILE)

        def post(self,value,send,frame):
            operation = self.dist.isend if send else self.dist.irecv
            keyword = {'dst' if send else 'src':self.peer,'group':self.group}
            work = operation(value,**keyword)
            frame['references'].append(value)
            frame['works'].append(work)
            self.stats['transport_bytes'] += value.numel()*value.element_size()
            return work

        def frame(self):
            self.reap()
            return dict(references=[],works=[])

        def complete(self,frame):
            for work in frame['works']:work.wait()
            event = self.cuda.Event()
            event.record()
            frame['event'] = event
            self.retired.append(frame)
            self.stats['completed_frames'] += 1

        def reap(self):
            self.retired[:] = [frame for frame in self.retired if not frame['event'].query()]

        def sender_forward(self,x,original,recompute):
            assert self.active is None and tuple(x.shape[:2]) == (1,self.tokens)
            start,end = interval(self.tokens)
            frame = self.frame()
            remote_x = x[:,start:end].detach().contiguous()
            remote_y = torch.empty_like(remote_x)
            frame['stamp'] = (x,x._version)
            self.post(remote_x,True,frame)
            received = self.post(remote_y,False,frame)
            with torch.set_grad_enabled(recompute):
                local_x = tuple(part.detach().requires_grad_(recompute)
                    for part in (x[:,:start],x[:,end:]))
                local_y = tuple(original(part) for part in local_x)
            received.wait()
            result = torch.cat((local_y[0],remote_y,local_y[1]),dim=1)
            if recompute:
                frame.update(local_x=local_x,local_y=local_y)
                self.active = frame
                self.stats['replay_calls'] += 1
            else:
                self.complete(frame)
                self.stats['forward_calls'] += 1
            return result,frame

        def sender_backward(self,frame,incoming):
            assert frame is self.active
            x,version = frame['stamp']
            assert x._version == version, 'Frozen MLP input mutated'
            start,end = interval(self.tokens)
            remote_go = incoming[:,start:end].contiguous()
            remote_gx = torch.empty_like(remote_go)
            self.post(remote_go,True,frame)
            received = self.post(remote_gx,False,frame)
            local_gx = torch.autograd.grad(frame['local_y'],frame['local_x'],
                (incoming[:,:start],incoming[:,end:]))
            received.wait()
            result = torch.cat((local_gx[0],remote_gx,local_gx[1]),dim=1)
            del frame['local_x'],frame['local_y'],frame['stamp']
            self.active = None
            self.complete(frame)
            self.stats['backward_calls'] += 1
            return result

        def helper_forward(self,x,original,recompute):
            assert self.active is None and tuple(x.shape[:2]) == (1,self.tokens)
            frame = self.frame()
            remote_x = torch.empty((1,ROWS,x.shape[-1]),device=x.device,dtype=x.dtype)
            received = self.post(remote_x,False,frame)
            own_y = original(x)
            received.wait()
            remote_x.requires_grad_(recompute)
            with torch.set_grad_enabled(recompute):remote_y = original(remote_x)
            self.post(remote_y.detach().contiguous(),True,frame)
            if recompute:
                frame.update(remote_x=remote_x,remote_y=remote_y)
                self.active = frame
                self.stats['replay_calls'] += 1
                return Anchor.apply(own_y,self,frame)
            self.complete(frame)
            self.stats['forward_calls'] += 1
            return own_y

        def helper_backward(self,frame):
            assert frame is self.active
            remote_x,remote_y = frame['remote_x'],frame['remote_y']
            incoming = torch.empty_like(remote_y)
            self.post(incoming,False,frame).wait()
            remote_gx, = torch.autograd.grad(remote_y,remote_x,incoming)
            self.post(remote_gx.contiguous(),True,frame)
            del frame['remote_x'],frame['remote_y']
            self.active = None
            self.complete(frame)
            self.stats['backward_calls'] += 1

        def forward(self,x,original,*,recompute):
            assert x.requires_grad == recompute
            if self.sender:return Sender.apply(x,self,original,recompute)
            return self.helper_forward(x,original,recompute)

        def close(self):
            assert self.active is None
            self.cuda.synchronize()
            self.reap()
            assert not self.retired
            assert self.stats['forward_calls'] == self.stats['replay_calls'] == self.stats['backward_calls']
            self.stats['closed'] = True

    return State


@contextmanager
def binding(policy,torch,weights,state):
    restores = []
    try:
        for index,layer in enumerate(policy.text_model.layers):
            module = layer.mlp
            assert all(not p.requires_grad for p in module.parameters())
            original = module.forward
            def forward(_module,inputs,_original=original,_index=index):
                assert weights.cursor.window[1] == _index
                stage = weights.cursor.stage
                assert stage in ('forward','recompute')
                return state.forward(inputs,_original,recompute=stage == 'recompute')
            replacement = MethodType(forward,module)
            module.forward = replacement
            restores.append((module,original,replacement))
        yield state.stats
        state.close()
    except BaseException:
        state.stats['failed'] = True
        FAILED_STATES.append(state)
        raise
    finally:
        for module,original,replacement in reversed(restores):
            assert module.forward is replacement
            module.forward = original
        REPORTS.append(dict(state.stats,pending_frames=len(state.retired),active_frame=state.active is not None))
