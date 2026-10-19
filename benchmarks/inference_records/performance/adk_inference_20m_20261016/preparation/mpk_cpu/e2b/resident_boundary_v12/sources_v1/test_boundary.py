import importlib.util,sys,types,unittest
from pathlib import Path
p=Path(__file__).with_name('boundary.py');spec=importlib.util.spec_from_file_location('resident_boundary',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
class TestBoundary(unittest.TestCase):
    def setUp(self):
        sys.modules['bridge']=types.SimpleNamespace(inspect_tensor=lambda *a:None,validate_bindings=lambda *a:None)
    def test_stale_runtime_rejected_before_binding(self):
        sys.modules['bridge']=types.SimpleNamespace(inspect_tensor=lambda *a:None,validate_bindings=lambda *a:None)
        b=types.SimpleNamespace(_require_live=lambda:None,epoch='e',state='ready',generated=(2,))
        with self.assertRaisesRegex(ValueError,'stale descriptors'):
            m.bind(types.SimpleNamespace(_model_tensors={'token':object()}),b,'e',None,None,None,None)
    def test_wrong_epoch_before_any_tensor_access(self):
        b=types.SimpleNamespace(_require_live=lambda:None,epoch='old',state='ready',generated=(2,))
        with self.assertRaisesRegex(ValueError,'epoch'):
            m.bind(types.SimpleNamespace(_model_tensors={}),b,'new',None,None,None,None)
    def test_late_stream_change_rejected(self):
        b=types.SimpleNamespace(_require_live=lambda:None,epoch='e',runtime=object(),stream=object(),state='ready',generated=(2,))
        with self.assertRaisesRegex(ValueError,'stream/runtime'):
            m.validate_before_launch(b.runtime,b,'e',object(),{}, {})
    def test_changed_native_reference_rejected(self):
        r=types.SimpleNamespace(_model_tensors={'weight':object()});stream=object()
        b=types.SimpleNamespace(_require_live=lambda:None,epoch='e',runtime=r,stream=stream,state='ready',generated=(2,),tensors={'weight':object()})
        with self.assertRaisesRegex(ValueError,'canonical native'):
            m.validate_before_launch(r,b,'e',stream,{}, {})
    def test_real_interval_and_device_guards(self):
        path=Path(__file__).parents[2]/'vllm_adapter'/'bridge.py'
        spec=importlib.util.spec_from_file_location('actual_bridge_guards',path);actual=importlib.util.module_from_spec(spec);sys.modules[spec.name]=actual;spec.loader.exec_module(actual)
        B=actual.Binding
        def scalar(name,ptr,device=0):return B(name,ptr,ptr,8,0,(1,),(1,),8,'torch.int64',True,'cuda',device)
        token=scalar('token',4096);pos=scalar('position',8192);logits=B('logits_softcap',16384,16384,524288,0,(1,262144),(262144,1),2,'torch.bfloat16',True,'cuda',0)
        model={'token':token,'position':pos,'logits_softcap':logits};r=types.SimpleNamespace(_model_tensors=dict(model));stream=object()
        b=types.SimpleNamespace(_require_live=lambda:None,epoch='e',runtime=r,stream=stream,state='ready',generated=(2,),tensors={},bindings={},export={'device_index':0},wait_ready=lambda stream:None)
        sys.modules['bridge']=types.SimpleNamespace(inspect_tensor=lambda name,t,w:t,validate_bindings=actual.validate_bindings)
        for control,error in [(scalar('resident_next_token',4096),'overlap'),(scalar('resident_next_token',1048576,1),'mixed-device')]:
            r._model_tensors['resident_next_token']=control
            with self.assertRaisesRegex(ValueError,error):m.validate_before_launch(r,b,'e',stream,model,{'resident_next_token':control})
    def test_driver_never_accepts_external_symbols(self):
        import ast
        tree=ast.parse(Path(__file__).with_name('model_decode.py').read_text());fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef))
        self.assertNotIn('symbols',[a.arg for a in fn.args.args]);text=ast.unparse(fn)
        self.assertLess(text.index('validate_before_launch(runtime'),text.index('runtime(default_stream=stream)'))
        self.assertIn("bridge.state = 'awaiting_accept'",text)
if __name__=='__main__':unittest.main()
