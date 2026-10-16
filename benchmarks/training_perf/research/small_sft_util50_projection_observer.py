"""Actual per-layer projection VJP enclosures; no decoder backward module wrappers."""
from contextlib import contextmanager
import importlib.util
from pathlib import Path
p=Path(__file__).with_name('small_sft50_layer_observer_v2.py')
spec=importlib.util.spec_from_file_location('projection_observer_parent',p)
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
query=base.query
require=query.frozen.require
RECORDS_PER_UPDATE=142


class Observer(base.Observer):
    def install_small(self,torch,policy,phase):
        super().install_small(torch,policy,phase)
        for index,layer in enumerate(self.layers):
            def before(module,inputs,index=index):
                if self.active_forward():self.projection_start[index]=self.small_linear[1]
            def after(module,inputs,output,index=index):
                if self.active_forward():
                    def capture():
                        value=self.small_linear[1]-self.projection_start[index]-self.mlp_work[index]
                        require(value>=0 and index not in self.projection_work,'Disjoint original per-layer projection ledger')
                        self.projection_work[index]=value
                        self.projection_hooks(index,inputs,output,value)
                    self.safe(capture)
            self.handles.extend((layer.register_forward_pre_hook(before),layer.register_forward_hook(after)))

    def projection_hooks(self,index,inputs,output,value):
        require(len(inputs)>=2 and all(self.torch.is_tensor(t)and t.requires_grad for t in inputs[:2])
          and inputs[0]is not inputs[1]and self.torch.is_tensor(output)and output.requires_grad,
          'Original differentiable decoder hidden state, distinct per-layer input slice and output')
        state=dict(ticket=None,begun=False,completed=set())
        def incoming(gradient):
            def capture():
                require(self.phase()=='backward'and not state['begun'],'One original decoder output gradient')
                state['begun']=True
                state['ticket']=self.begin('small_original_decoder_projection_VJP_'+str(index),'backward',value)
            self.safe(capture)
            return None
        self.tensor_handles.append(output.register_hook(incoming))
        for number,tensor in enumerate(inputs[:2]):
            def completed(gradient,number=number):
                def capture():
                    require(state['begun']and number not in state['completed'],'Each original decoder input gradient once')
                    state['completed'].add(number)
                    if len(state['completed'])==2:
                        ticket=state['ticket']
                        if ticket:
                            ticket['row'].update(projection_layer_index=index,projection_input_gradients=2,
                              projection_hidden_and_per_layer_input_completed=True)
                        self.end(ticket);self.projection_completed.append(index)
                self.safe(capture)
                return None
            self.tensor_handles.append(tensor.register_hook(completed))

    @contextmanager
    def small_forward(self,*args,**kwargs):
        self.projection_start={};self.projection_work={};self.projection_completed=[]
        with super().small_forward(*args,**kwargs):yield

    def finish_backward(self,ticket):
        super().finish_backward(ticket)
        require(sorted(self.projection_work)==sorted(self.projection_completed)==list(range(35)),
          'All35 decoder projection VJPs have both original input-gradient witnesses')
        projected=sum(self.projection_work.values());original=self.summaries[-1]['backward_residual_flops']
        require(0<=projected<=original,'Projection work is subtracted from the original backward residual')
        if ticket:ticket['row']['useful_flops']=original-projected
        self.summaries[-1].update(backward_residual_flops=original-projected,
          decoder_projection_backward_flops=projected,decoder_projection_layers=35,records_expected=RECORDS_PER_UPDATE)

    def receipt(self):
        result=super().receipt()
        result.update(fine_observer_version=4,decoder_projection_brackets=35,
          projection_scope='Original output gradient through BOTH hidden-state and per-layer-input gradients; Tensor hooks return None, no module backward wrappers/copies/fences; original Linear flags minus MLP credit.')
        return result
