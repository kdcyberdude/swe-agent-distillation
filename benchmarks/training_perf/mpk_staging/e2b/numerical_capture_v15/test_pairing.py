"""CPU-only shared-activation protocol regression; no Torch import."""
from pathlib import Path
import ast,sys,unittest
sys.path.insert(0,str(Path(__file__).parent))
from pairing import install_pair
class Value:
    ndim=2
    def __init__(self,width,label):self.shape=(1,width);self.label=label
class Handle:
    def remove(self):pass
class Module:
    def __init__(self,fn):self.fn=fn;self.pre=[];self.post=[]
    def register_forward_hook(self,fn):self.post.append(fn);return Handle()
    def register_forward_pre_hook(self,fn):self.pre.append(fn);return Handle()
    def __call__(self,x):
        for fn in self.pre:fn(self,(x,))
        out=self.fn(x)
        for fn in self.post:fn(self,(x,),out)
        return out
class Activation:
    def forward_cuda(self,x):return Value(x.shape[1]//2,x.label+'-activated')
    def __init__(self):self._forward_method=self.forward_cuda;self.forward=self.forward_cuda
    def __call__(self,x):return self.forward(x)
class MLP:
    def __init__(self,layer,act):
        self.act_fn=act;self.gate_up_proj=Module(lambda x:(Value(12,layer),None));self.down_proj=Module(lambda x:(x,None))
    def __call__(self,x):
        gate,_=self.gate_up_proj(x);value=self.act_fn(gate);out,_=self.down_proj(value);return out
class Tests(unittest.TestCase):
    def test_shared_activation_keeps_unique_layer_and_output_object(self):
        shared=Activation();rows={};handles=[];events=[]
        def clone(v):return Value(v.shape[1],v.label)
        def event():events.append(True);return len(events)
        models=[MLP(str(i),shared) for i in (0,15)]
        expected=[]
        for i,m in zip((0,15),models):
            install_pair(m,str(i)+'.mlp.act_fn',rows,handles,clone,lambda:None,event)
            m.down_proj.register_forward_pre_hook(lambda mod,args:expected.append(args[0]))
        for m in models:
            out=m(Value(3,'input'));self.assertIs(out,expected[-1])
        self.assertEqual(rows['0.mlp.act_fn']['x'].label,'0')
        self.assertEqual(rows['15.mlp.act_fn']['x'].label,'15')
        self.assertEqual(rows['0.mlp.act_fn']['native'].label,'0-activated')
        self.assertEqual(rows['15.mlp.act_fn']['native'].label,'15-activated')
        self.assertEqual(len(rows),2);self.assertEqual(len(handles),4)
    def test_compilation_or_capture_rejected_before_snapshot(self):
        rows={};m=MLP('0',Activation())
        def blocked():raise RuntimeError('compiled/capture tracing')
        install_pair(m,'0.mlp.act_fn',rows,[],lambda v:self.fail('cloned before guard'),blocked,lambda:None)
        with self.assertRaisesRegex(RuntimeError,'compiled/capture'):m(Value(3,'x'))
        self.assertEqual(rows,{})
    def test_shared_rope_uses_unique_parent_boundaries(self):
        class Rope:
            def __call__(self,x):return Value(x.shape[1],x.label+'-rotated')
        class Attention:
            def __init__(self,label,rope):
                self.rotary_emb=rope;self.q_norm=Module(lambda x:Value(x.shape[1],label));self.attn=Module(lambda x:x)
            def __call__(self,x):return self.attn(self.rotary_emb(self.q_norm(x)))
        rope=Rope();parents=[Attention(label,rope) for label in ('layer0','layer4')];rows={}
        for label,parent in zip(('layer0','layer4'),parents):
            parent.q_norm.register_forward_hook(lambda mod,args,out,label=label:rows.__setitem__(label+'_before',out.label))
            parent.attn.register_forward_pre_hook(lambda mod,args,label=label:rows.__setitem__(label+'_after',args[0].label))
            original=[];parent.attn.register_forward_pre_hook(lambda mod,args:original.append(args[0]))
            result=parent(Value(8,'input'));self.assertIs(result,original[-1])
        self.assertIs(parents[0].rotary_emb,parents[1].rotary_emb)
        self.assertEqual(rows,{'layer0_before':'layer0','layer0_after':'layer0-rotated','layer4_before':'layer4','layer4_after':'layer4-rotated'})
        source=Path(__file__).with_name('early_observer.py').read_text()
        self.assertNotIn('rotary_emb.register_forward',source)
        self.assertNotIn('act_fn.register_forward',source)
    def test_actual_native_sequence(self):
        source=Path('benchmarks/.venv/lib/python3.12/site-packages/vllm/model_executor/models/gemma4.py')
        tree=ast.parse(source.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Gemma4MLP')
        fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='forward')
        calls=[n.func.attr for n in ast.walk(fn) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and isinstance(n.func.value,ast.Name) and n.func.value.id=='self']
        self.assertEqual(calls,['gate_up_proj','act_fn','down_proj'])
        self.assertNotIn('torch',sys.modules)
if __name__=='__main__':unittest.main()
