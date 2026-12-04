import torch

from small_sft62_local_capture import Capture


def test_tensor_post_accumulate_copies_before_node_post_hook(tmp_path):
    parameters = [torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.bfloat16)) for _ in range(100)]
    names = ['parameter'+str(i) for i in range(100)]
    capture = Capture(torch,rank=0,output=tmp_path)
    capture.attach(parameters,names)
    events = []
    node_handles = []
    # Like DDP's Reducer, retain strong references to leaf accumulators.
    # Parameters retain weak references; a RemovableHandle does not own its Node.
    nodes = [torch.autograd.graph.get_gradient_edge(p).node for p in parameters]
    for index,node in enumerate(nodes):
        def node_post(inputs,outputs,index=index):
            assert f'update1.parameter_{index}' in capture.local
            events.append(index)
            return None
        node_handles.append(node.register_hook(node_post))
    capture.set_update(1)
    sum(p.square().sum() for p in parameters).backward()
    assert sorted(events) == list(range(100))
    for index,p in enumerate(parameters):
        assert torch.equal(capture.local[f'update1.parameter_{index}'],p.grad)
        assert capture.local[f'update1.parameter_{index}'].data_ptr() != p.grad.data_ptr()
    capture.close()
    assert not capture.handles
    for handle in node_handles:
        handle.remove()


def test_retained_local_gradients_survive_reuse_and_restore(tmp_path):
    parameters = [torch.nn.Parameter(torch.tensor([1.,2.],dtype=torch.bfloat16)) for _ in range(100)]
    capture = Capture(torch,rank=0,output=tmp_path)
    capture.attach(parameters,['p'+str(i) for i in range(100)])
    for update,factor in ((0,1.),(1,2.)):
        for p in parameters:
            p.grad = None
        capture.set_update(update)
        sum((p*factor).sum() for p in parameters).backward()
    for index in range(100):
        assert torch.equal(capture.local[f'update0.parameter_{index}'],torch.ones(2,dtype=torch.bfloat16))
        assert torch.equal(capture.local[f'update1.parameter_{index}'],torch.full((2,),2.,dtype=torch.bfloat16))
    capture.close()
    assert not capture.handles


def test_decoder_samples_keep_checkpoint_replay_and_gradients(tmp_path):
    from types import SimpleNamespace
    from torch.utils.checkpoint import checkpoint
    class Layer(torch.nn.Module):
        def forward(self,x):
            return torch.sin(x)
    layers = torch.nn.ModuleList([Layer() for _ in range(35)])
    policy = SimpleNamespace(text_model=SimpleNamespace(layers=layers))
    capture = Capture(torch,rank=2,output=tmp_path)
    capture.attach_decoder(policy)
    capture.set_update(1)
    values = torch.linspace(-.5,.5,7*1536,dtype=torch.float32).to(torch.bfloat16).reshape(1,7,1536)
    x = values.clone().requires_grad_()
    y = x
    for layer in layers:
        y = checkpoint(layer,y,use_reentrant=False)
    y.sum().backward()
    captured_gradient = x.grad.clone()
    capture.close()
    assert len(capture.layers_seen) == 70 and len(capture.samples) == 140
    x = values.clone().requires_grad_()
    y = x
    for layer in layers:
        y = checkpoint(layer,y,use_reentrant=False)
    y.sum().backward()
    assert torch.equal(captured_gradient,x.grad)
    assert torch.equal(capture.samples['layer0.input.gradient'],x.grad)
