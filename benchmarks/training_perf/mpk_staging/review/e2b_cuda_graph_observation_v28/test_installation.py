import unittest,weakref,gc
from types import SimpleNamespace as NS,MethodType
from installation import FreshCaptureProof,Installation,CopySink
from boundary import Epoch
class Tests(unittest.TestCase):
 def test_actual_held_method_once_private_globals(self):
  class Runner:
   def call(self,args):return 'native'
  r=Runner();held=r.call;holder=NS(current_callable=held);module=NS(call=held)
  private={};exec('def call(self,args): return "observed"',private);replacement=MethodType(private['call'],r)
  proof=FreshCaptureProof(True,False,False,'loadedbinary-and-args-receipt','live-request-epoch')
  install=Installation();install.install(holder,'current_callable',held,replacement,proof)
  self.assertEqual(holder.current_callable([]),'observed');self.assertEqual(module.call([]),'native')
  with self.assertRaises(ValueError):install.install(holder,'current_callable',replacement,replacement,proof)
 def test_replay_capture_wrong_holder_rejected(self):
  class R:
   def call(self,args):pass
  r=R();held=r.call;holder=NS(current_callable=held)
  for proof in (FreshCaptureProof(False,False,False,'x','y'),FreshCaptureProof(True,True,False,'x','y'),FreshCaptureProof(True,False,True,'x','y'),FreshCaptureProof(True,False,False,'','y')):
   with self.assertRaises(ValueError):Installation().install(holder,'current_callable',held,held,proof)
  with self.assertRaises(ValueError):Installation().install(holder,'current_callable',r.call,held,FreshCaptureProof(True,False,False,'x','y'))
 def test_sink_does_not_retain_source(self):
  class Source:pass
  src=Source();ref=weakref.ref(src);seen=[]
  sink=CopySink({'a':'owned'},lambda dst,source,stream,epoch:seen.append((dst,stream,epoch.actual_tokens)),Epoch('r','e','decode',6,1,300,300))
  sink('a',src,17,6);del src;gc.collect();self.assertIsNone(ref());self.assertEqual(seen,[('owned',17,1)])
  with self.assertRaises(ValueError):sink('a',Source(),17,1)
if __name__=='__main__':unittest.main()
