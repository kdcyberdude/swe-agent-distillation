"""CPU routing guards; compiled metadata mutation checks are closed separately."""
from unittest.mock import patch
import threading
import unittest
import bridge as module


class Guard:
    def __init__(self,tensors,position):
        self.original=dict(tensors);self.position=position;self.calls=0;self.fail=False
    def check(self,tensors,position):
        self.calls+=1
        if self.fail or tensors!=self.original or position is not self.position:
            raise RuntimeError('native tensor metadata changed')


class Tests(unittest.TestCase):
    def fixture(self):
        weight=object();position=object()
        b=module.E2BBridge.__new__(module.E2BBridge)
        b.tensors={'weight':weight};b.export=dict(released=False,device_index=0)
        b.thread_id=threading.get_ident();b.state='ready';b._metadata_guard=None
        b.runtime=object();b.stream=object();b.prompt=(1,2);b.generated=(3,);b.max_new_tokens=8
        b.bindings={'weight':module.Binding('weight',1000,1000,32,0,(16,),(1,),2,'torch.bfloat16',False)}
        def inspect(name,tensor,writable=False):
            if name=='position':return module.Binding(name,2000,2000,8,0,(1,),(1,),8,'torch.int64',True)
            self.assertIs(tensor,weight)
            return b.bindings[name]
        return b,position,inspect

    def test_guard_installs_after_full_validation_and_runs_each_decode(self):
        b,p,inspect=self.fixture()
        with patch.object(module,'inspect_tensor',side_effect=inspect) as reads:
            b.install_metadata_guard(Guard,p)
            self.assertEqual(reads.call_count,2)
            guard=b._metadata_guard
            self.assertEqual(guard.calls,1)
            reads.side_effect=AssertionError('Per-token Python metadata inspection was not replaced')
            result=b.decode_step(3,p,lambda token,pos,position,stream:'actual-logits')
        self.assertEqual(result,'actual-logits')
        self.assertEqual(guard.calls,2)
        self.assertEqual(b.state,'awaiting_accept')

    def test_changed_metadata_stops_before_compiled_step(self):
        b,p,inspect=self.fixture()
        with patch.object(module,'inspect_tensor',side_effect=inspect):b.install_metadata_guard(Guard,p)
        b._metadata_guard.fail=True
        executed=[]
        with self.assertRaisesRegex(RuntimeError,'metadata changed'):
            b.decode_step(3,p,lambda *args:executed.append(True))
        self.assertEqual(executed,[])

    def test_export_thread_and_token_checks_precede_native_guard(self):
        for failure in ('released','thread','token'):
            b,p,inspect=self.fixture()
            with patch.object(module,'inspect_tensor',side_effect=inspect):b.install_metadata_guard(Guard,p)
            if failure=='released':b.export['released']=True
            if failure=='thread':b.thread_id+=1
            token=4 if failure=='token' else 3
            with self.assertRaises((ValueError,RuntimeError)):
                b.decode_step(token,p,lambda *args:self.fail('Invalid request executed'))
            self.assertEqual(b._metadata_guard.calls,1)


if __name__=='__main__':unittest.main()
