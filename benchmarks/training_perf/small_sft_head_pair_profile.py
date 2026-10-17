"""CPU scopes around unchanged batched pair math and actual request waits."""
from types import SimpleNamespace

from small_sft_head_pair_batched import HeadPair as Original


class Wait:
    def __init__(self,torch,work,label):
        self.torch,self.work,self.label=torch,work,label

    def wait(self):
        with self.torch.profiler.record_function(self.label):
            return self.work.wait()


class HeadPair(Original):
    def __init__(self,torch,dist,group,rank,own,partial):
        def annotate(function,label):
            def run(*args):
                with torch.profiler.record_function(label):return function(*args)
            return run
        def tagged(provider,label):
            return SimpleNamespace(forward=annotate(provider.forward,label+'.forward'),
                                   backward=annotate(provider.backward,label+'.backward'))
        super().__init__(torch,dist,group,rank,tagged(own,'own8'),
                         tagged(partial,'local7' if rank==2 else 'remote1'))

    def send(self,tensor):
        label='peer.send.'+str(tensor.numel()*tensor.element_size())
        with self.torch.profiler.record_function(label):work=super().send(tensor)
        return Wait(self.torch,work,label+'.wait')

    def receive(self,tensor):
        label='peer.receive.'+str(tensor.numel()*tensor.element_size())
        with self.torch.profiler.record_function(label):work=super().receive(tensor)
        return Wait(self.torch,work,label+'.wait')
