"""Concrete E2B DAG -> patched MPK builders; no GPU/model loading on import.

Caller supplies actual original BF16 weights, scale buffers, original RoPE caches
and native-prefilled contiguous KV via real attached DTensors. No placeholders,
reference answers or synthetic weights are produced by this lowerer. Instantiation
must happen only inside a coordinator-admitted GPU runtime or a genuine CPU-only
Mirage code-generation interface. It does NOT implement device token progression.
"""
import math

class E2BLowerer:
    operations={'lookup','mul','bf16_linear','rmsnorm_cast_weight','add','slice',
                'gemma_rope','kv_store','gemma_attention','gelu_tanh_mul','gelu_tanh',
                'div_scalar','tanh','mul_scalar'}
    def __init__(self,runtime,symbols,bf16,float32,owner_store,attention):
        self.runtime=runtime
        self.symbols=dict(symbols)
        self.bf16=bf16;self.float32=float32
        # Require real model-specific methods, not generic paged_attention.
        self.owner_store=owner_store
        self.attention=attention
        for method in ('gemma4_rmsnorm_layer','gemma4_rope_layer','gemma4_elementwise_layer','gemma4_linear_layer'):
            if not callable(getattr(runtime,method,None)):
                raise NotImplementedError('missing exact MPK API '+method)
        if not callable(owner_store) or not callable(attention):
            raise NotImplementedError('dedicated Gemma4 KV owner store/attention APIs required')
        self.emitted=[]

    def build(self,graph):
        produced=set()
        required=set()
        for task in graph.tasks:
            for name in task.inputs:
                if name not in produced:required.add(name)
            produced.add(task.output)
        required.update(('rope.sliding_attention','rope.full_attention'))
        missing=sorted(required-set(self.symbols))
        if missing:raise ValueError('missing original model/cache symbols: '+', '.join(missing))
        return graph.emit(self)

    def matrix(self,tensor,width=None):
        n=math.prod(tensor.shape)
        w=width or n
        if tensor.num_dims==2 and tensor.shape==(n//w,w):return tensor
        if n%w:raise ValueError('nonintegral model tensor reshape')
        return self.runtime.view(tensor,(n//w,w))

    def emit(self,task):
        p=self.runtime;a=task.attrs
        if task.op=='kv_store':
            owner=a['owner']; cache=self.symbols[f'cache.{owner}']
            k,v,pos=[self.symbols[n] for n in task.inputs[:3]]
            self.owner_store(self.matrix(k),self.matrix(v),pos,cache['k'],cache['v'],cache['k'].shape[-1])
            self.symbols[task.output]=cache
            self.emitted.append(task.output);return
        if task.op=='gemma_attention':
            q=self.symbols[task.inputs[0]];cache=self.symbols[task.inputs[1]];pos=self.symbols['position']
            # A current-owner write must have been emitted earlier, including
            # shared reads whose owner belongs to another layer.
            if task.inputs[3] not in self.emitted:raise ValueError('missing KV owner dependency')
            d=cache['k'].shape[-1]
            q=p.view(q,(8,d))
            out=p.new_tensor((8,d),dtype=self.bf16,name=task.output)
            self.attention(q,cache['k'],cache['v'],pos,out,d,a['window'])
            self.symbols[task.output]=self.matrix(out)
            self.emitted.append(task.output);return
        out_shape=task.shape
        x=self.symbols[task.inputs[0]]
        if task.op=='rmsnorm_cast_weight':
            width=a.get('normalized_width',out_shape[-1]);x=self.matrix(x,width)
            out=p.new_tensor(tuple(x.shape),dtype=self.bf16,name=task.output)
            weight=self.symbols[task.inputs[1]] if len(task.inputs)==2 else None
            p.gemma4_rmsnorm_layer(x,weight,out)
        elif task.op=='gemma_rope':
            x=self.matrix(x);d=a['head_dim']
            kind='full_attention' if a['proportional'] else 'sliding_attention'
            cache=self.symbols['rope.'+kind]
            out=p.new_tensor(tuple(x.shape),dtype=self.bf16,name=task.output)
            p.gemma4_rope_layer(x,cache,self.symbols['position'],out,d)
        else:
            width=math.prod(out_shape)
            out=p.new_tensor((1,width),dtype=self.bf16,name=task.output)
            if task.op=='bf16_linear':
                p.gemma4_linear_layer(self.matrix(x),self.symbols[task.inputs[1]],out)
            else:
                mode={'lookup':7,'mul':1,'add':0,'slice':8,'gelu_tanh_mul':10,
                      'gelu_tanh':5,'div_scalar':2,'tanh':3,'mul_scalar':4}[task.op]
                other=self.symbols[task.inputs[1]] if len(task.inputs)>1 else None
                aux=a.get('offset',0)
                if task.op=='lookup':
                    aux=other.shape[0]*(1 if a.get('invalid_token_maps_to_zero') else -1)
                else:x=self.matrix(x)
                if task.op in ('mul','add'):
                    if math.prod(other.shape)==1:
                        if task.op!='mul':raise ValueError('unexpected model scalar add')
                        other=p.view(other,(1,)) if other.shape!=(1,) else other
                        mode=9;aux=1 if other.dtype==self.float32 else 0
                    else:other=self.matrix(other)
                if task.op in ('mul_scalar','div_scalar') and a['value']!=30:
                    raise ValueError('unexpected original softcap')
                p.gemma4_elementwise_layer(mode,x,out,other,aux)
        self.symbols[task.output]=out
        self.emitted.append(task.output)

    def finish(self):
        return {'logits':self.symbols['logits_softcap'],'emitted_tasks':tuple(self.emitted),
                'scope':'native-prefill/contiguous-KV one-token graph; no device generation loop'}
